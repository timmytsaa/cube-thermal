"""Lumped-parameter (nodal) thermal network solver.

Governing equation for every non-boundary node i (SINDA/ESATAN-style formulation):

    C_i dT_i/dt = Q_i(t) + sum_j G_ij (T_j - T_i) + sigma * sum_j R_ij (T_j^4 - T_i^4)

    C_i  : thermal capacitance [J/K]  (C_i = 0 -> arithmetic node, solved algebraically)
    G_ij : linear (conductive/convective) conductor [W/K]
    R_ij : radiative conductor  eps*A*F (or Gebhart/script-F exchange area) [m^2]
    Q_i  : external / internal heat load [W]

Boundary nodes have prescribed temperatures (constant or a function of time).

Time integration is fully implicit (backward Euler or BDF2) with a Newton-Raphson
solve of the non-linear (T^4) system at every step, so large time steps are stable.
Time-dependent conductors / boundary temperatures can be updated through "hooks"
that are called at the start of each step (lagged in temperature, implicit in time).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from .constants import SIGMA, KELVIN

Number = Union[int, float]


@dataclass
class Heater:
    """Thermostatically controlled heater with hysteresis (on below T_on, off above T_off)."""
    node: str
    power: float          # [W]
    T_on: float           # [K]
    T_off: float          # [K]
    state: bool = False


@dataclass
class TransientResult:
    t: np.ndarray                     # [nt] time [s]
    T: np.ndarray                     # [nt, N] temperature [K]
    names: List[str]
    heater_state: Dict[str, np.ndarray] = field(default_factory=dict)
    energy: Dict[str, float] = field(default_factory=dict)
    newton_iterations: int = 0
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def index(self) -> Dict[str, int]:
        return {n: i for i, n in enumerate(self.names)}

    def T_K(self, name: str) -> np.ndarray:
        return self.T[:, self.index[name]]

    def T_C(self, name: str) -> np.ndarray:
        return self.T[:, self.index[name]] - KELVIN

    def window(self, t_from: float) -> "TransientResult":
        m = self.t >= t_from - 1e-9
        hs = {k: v[m] for k, v in self.heater_state.items()}
        return TransientResult(self.t[m], self.T[m], list(self.names), hs, dict(self.energy),
                               self.newton_iterations, dict(self.extra))

    def summary(self, nodes: Optional[Sequence[str]] = None, t_from: float = -np.inf):
        """Min / max / mean temperature [degC] per node for t >= t_from."""
        m = self.t >= t_from
        out = {}
        for n in (nodes or self.names):
            Tc = self.T_C(n)[m]
            out[n] = dict(min=float(Tc.min()), max=float(Tc.max()), mean=float(Tc.mean()))
        return out

    def to_csv(self, path: str, nodes: Optional[Sequence[str]] = None, celsius: bool = True):
        nodes = list(nodes or self.names)
        cols = [self.t] + [(self.T_C(n) if celsius else self.T_K(n)) for n in nodes]
        hdr = "time_s," + ",".join(f"{n}_{'C' if celsius else 'K'}" for n in nodes)
        np.savetxt(path, np.column_stack(cols), delimiter=",", header=hdr, comments="", fmt="%.6g")


class ThermalNetwork:
    """General thermal network (nodes + linear and radiative conductors)."""

    def __init__(self, name: str = "network"):
        self.name = name
        self.names: List[str] = []
        self._C: List[float] = []
        self._T0: List[float] = []
        self._kind: List[str] = []
        self._Q: List[float] = []
        self._bfun: Dict[int, Callable[[float], float]] = {}
        self._Cfun: Dict[int, Callable[[float], float]] = {}
        self._Gd: Dict[tuple, float] = {}
        self._Rd: Dict[tuple, float] = {}
        self.load_functions: List[Callable[[float, np.ndarray], np.ndarray]] = []
        self.hooks: List[Callable[["ThermalNetwork", float, np.ndarray], None]] = []
        self.heaters: List[Heater] = []
        self.meta: Dict[str, object] = {}
        self._final = False

    # ------------------------------------------------------------------ building
    @property
    def N(self) -> int:
        return len(self.names)

    def idx(self, name: str) -> int:
        try:
            return self._index[name]
        except AttributeError:
            return self.names.index(name)

    def add_node(self, name: str, C: float = 0.0, T0: float = 293.15, kind: Optional[str] = None,
                 Q: float = 0.0, C_of_T: Optional[Callable[[float], float]] = None) -> int:
        """Add a diffusion (C>0) or arithmetic (C=0) node. T0 in K.

        C_of_T : optional temperature-dependent capacitance C(T) [J/K]; the transient solver
                 evaluates it at the start of every step (lagged) and books energy as sum C*dT.
        """
        if name in self.names:
            raise ValueError(f"duplicate node {name!r}")
        if kind is None:
            kind = "diffusion" if C > 0 else "arithmetic"
        if kind not in ("diffusion", "arithmetic", "boundary"):
            raise ValueError(kind)
        self.names.append(name)
        self._C.append(float(C) if kind == "diffusion" else 0.0)
        self._T0.append(float(T0))
        self._kind.append(kind)
        self._Q.append(float(Q))
        if C_of_T is not None and kind == "diffusion":
            self._Cfun[len(self.names) - 1] = C_of_T
        self._final = False
        return len(self.names) - 1

    def capacitance(self, T: np.ndarray) -> np.ndarray:
        """Node capacitances [J/K] at temperatures T (constant unless C_of_T was given)."""
        if not self._Cfun:
            return self.C
        C = self.C.copy()
        for i, f in self._Cfun.items():
            C[i] = f(float(T[i]))
        return C

    def add_boundary(self, name: str, T: Union[Number, Callable[[float], float]]) -> int:
        """Boundary node with fixed temperature [K] (constant or function of time)."""
        T0 = T(0.0) if callable(T) else float(T)
        i = self.add_node(name, 0.0, T0, kind="boundary")
        if callable(T):
            self._bfun[i] = T
        return i

    def _key(self, a, b):
        i = a if isinstance(a, int) else self.names.index(a)
        j = b if isinstance(b, int) else self.names.index(b)
        if i == j:
            raise ValueError("self-coupling")
        return (min(i, j), max(i, j))

    def add_conductor(self, a, b, G: float):
        """Linear conductor G [W/K] between nodes a and b (accumulates)."""
        if G == 0:
            return
        k = self._key(a, b)
        self._Gd[k] = self._Gd.get(k, 0.0) + float(G)
        self._final = False

    def add_radiation(self, a, b, R: float):
        """Radiative conductor R = eps*A*F [m^2] between nodes a and b (accumulates)."""
        if R == 0:
            return
        k = self._key(a, b)
        self._Rd[k] = self._Rd.get(k, 0.0) + float(R)
        self._final = False

    def add_load(self, name: str, Q: float):
        self._Q[self.names.index(name)] += float(Q)
        self._final = False

    def add_load_function(self, fn: Callable[[float, np.ndarray], np.ndarray]):
        """fn(t, T) -> array of length N with additional loads [W]."""
        self.load_functions.append(fn)

    def add_hook(self, fn: Callable[["ThermalNetwork", float, np.ndarray], None]):
        """fn(net, t_new, T_current) called before each step (and before steady solves)."""
        self.hooks.append(fn)

    def add_heater(self, node: str, power: float, T_on_C: float, T_off_C: float):
        self.heaters.append(Heater(node, float(power), T_on_C + KELVIN, T_off_C + KELVIN))

    # ------------------------------------------------------------------ matrices
    def finalize(self):
        N = self.N
        self._index = {n: i for i, n in enumerate(self.names)}
        self.C = np.array(self._C, dtype=float)
        self.T0 = np.array(self._T0, dtype=float)
        self.Qconst = np.array(self._Q, dtype=float)
        self.kind = np.array(self._kind)
        self.G = np.zeros((N, N))
        for (i, j), g in self._Gd.items():
            self.G[i, j] = self.G[j, i] = g
        self.R = np.zeros((N, N))
        for (i, j), r in self._Rd.items():
            self.R[i, j] = self.R[j, i] = r
        self.bidx = np.where(self.kind == "boundary")[0]
        self.uidx = np.where(self.kind != "boundary")[0]
        self._final = True

    def set_conductor(self, a, b, G: float):
        """Overwrite a linear conductor value (use inside hooks)."""
        i, j = self.idx(a), self.idx(b)
        self.G[i, j] = self.G[j, i] = G

    def set_boundary_temperature(self, name: str, T: float):
        i = self.idx(name)
        self._bfun[i] = (lambda t, _T=float(T): _T)

    def _boundary_values(self, t: float, T: np.ndarray):
        for i in self.bidx:
            f = self._bfun.get(i)
            if f is not None:
                T[i] = f(t)

    def loads(self, t: float, T: np.ndarray) -> np.ndarray:
        Q = self.Qconst.copy()
        for fn in self.load_functions:
            Q += fn(t, T)
        for h in self.heaters:
            if h.state:
                Q[self.idx(h.node)] += h.power
        return Q

    def _update_heaters(self, T: np.ndarray):
        for h in self.heaters:
            Tn = T[self.idx(h.node)]
            if Tn < h.T_on:
                h.state = True
            elif Tn > h.T_off:
                h.state = False

    def net_flow(self, T: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """Net heat flow into every node [W] for temperature vector T."""
        G, R = self.G, self.R
        T4 = T ** 4
        return Q + G @ T - G.sum(1) * T + SIGMA * (R @ T4 - R.sum(1) * T4)

    def link_flow(self, T: np.ndarray, a, b) -> float:
        """Heat flow from node a to node b [W]."""
        i, j = self.idx(a), self.idx(b)
        return self.G[i, j] * (T[i] - T[j]) + SIGMA * self.R[i, j] * (T[i] ** 4 - T[j] ** 4)

    # ------------------------------------------------------------------ Newton core
    def _newton(self, T: np.ndarray, Q: np.ndarray, a_dt: np.ndarray, rhs_hist: np.ndarray,
                tol: float, max_iter: int, max_step: float = 50.0):
        u = self.uidx
        G, R = self.G, self.R
        Guu = G[np.ix_(u, u)]
        Ruu = R[np.ix_(u, u)]
        Gsum = G.sum(1)[u]
        Rsum = R.sum(1)[u]
        Gu = G[u]
        Ru = R[u]
        for it in range(1, max_iter + 1):
            T4 = T ** 4
            F = Q[u] + Gu @ T - Gsum * T[u] + SIGMA * (Ru @ T4 - Rsum * T4[u])
            res = a_dt * T[u] - rhs_hist - F
            T3 = T[u] ** 3
            J = -(Guu + 4.0 * SIGMA * Ruu * T3[None, :])
            J[np.diag_indices_from(J)] += a_dt + Gsum + 4.0 * SIGMA * Rsum * T3
            dT = np.linalg.solve(J, -res)
            m = np.max(np.abs(dT)) if dT.size else 0.0
            if m > max_step:
                dT *= max_step / m
            T[u] += dT
            # keep temperatures physical during early Newton iterations
            np.maximum(T, 1.0, out=T)
            if m < tol:
                return T, it
        raise RuntimeError(f"Newton did not converge (max dT={m:.3e} K) in {self.name}")

    # ------------------------------------------------------------------ solvers
    def steady_state(self, t: float = 0.0, T_guess: Optional[np.ndarray] = None,
                     tol: float = 1e-8, max_iter: int = 200, loads: Optional[np.ndarray] = None,
                     run_hooks: bool = True) -> np.ndarray:
        """Solve sum of heat flows = 0 for all non-boundary nodes (capacitances ignored)."""
        if not self._final:
            self.finalize()
        T = (self.T0 if T_guess is None else np.asarray(T_guess, float)).copy()
        self._boundary_values(t, T)
        if run_hooks:
            for h in self.hooks:
                h(self, t, T)
            self._boundary_values(t, T)
        Q = self.loads(t, T) if loads is None else np.asarray(loads, float)
        zeros = np.zeros(len(self.uidx))
        T, _ = self._newton(T, Q, zeros, zeros, tol, max_iter, max_step=30.0)
        return T

    def transient(self, t_end: float, dt: float, t_start: float = 0.0,
                  T_init: Optional[np.ndarray] = None, method: str = "bdf2",
                  save_every: int = 1, tol: float = 1e-7, max_iter: int = 40,
                  progress: Optional[Callable[[float], None]] = None) -> TransientResult:
        """Implicit transient integration from t_start to t_end with fixed step dt [s]."""
        if not self._final:
            self.finalize()
        method = method.lower()
        if method not in ("bdf2", "euler", "be"):
            raise ValueError("method must be 'bdf2' or 'euler'")
        for h in self.heaters:
            h.state = False
        u = self.uidx
        T = (self.T0 if T_init is None else np.asarray(T_init, float)).copy()
        Cu = self.capacitance(T)[u]
        variable_C = bool(self._Cfun)
        self._boundary_values(t_start, T)
        for h in self.hooks:
            h(self, t_start, T)
        self._boundary_values(t_start, T)
        self._update_heaters(T)
        # make arithmetic nodes consistent with the initial state
        if np.any(Cu == 0):
            Q0 = self.loads(t_start, T)
            ar = self.kind[u] == "arithmetic"
            if ar.any():
                Tc = T.copy()
                # solve only arithmetic nodes: temporarily give diffusion nodes huge capacitance
                big = np.where(ar, 0.0, 1e30)
                Tc, _ = self._newton(Tc, Q0, big, big * T[u], tol, max_iter)
                T = Tc

        nsteps = int(round((t_end - t_start) / dt))
        times = [t_start]
        hist = [T.copy()]
        hstate = {h.node + f"#{k}": [h.state] for k, h in enumerate(self.heaters)}
        T_prev = None
        total_it = 0
        # energy bookkeeping (trapezoidal), W -> J
        P_ext_prev = self._external_power(T, self.loads(t_start, T))
        E_ext = 0.0
        E_heater = 0.0
        E_stored = 0.0
        for n in range(nsteps):
            t_new = t_start + (n + 1) * dt
            if variable_C:
                Cu = self.capacitance(T)[u]
            Tn = T.copy()
            for h in self.hooks:
                h(self, t_new, T)
            self._boundary_values(t_new, Tn)
            self._update_heaters(T)
            Q = self.loads(t_new, T)
            if method == "bdf2" and T_prev is None:
                # BDF2 start-up: first step with sub-stepped backward Euler (keeps L-stability,
                # reduces the start-up error so the global error stays O(dt^2) with a small constant)
                nsub = 8
                hs = dt / nsub
                Ts = T.copy()
                t_old = t_new - dt
                for k in range(1, nsub + 1):
                    tk = t_old + k * hs
                    Tk = Ts.copy()
                    self._boundary_values(tk, Tk)
                    Qk = self.loads(tk, Ts)
                    Tk, it = self._newton(Tk, Qk, Cu / hs, Cu * Ts[u] / hs, tol, max_iter)
                    total_it += it
                    Ts = Tk
                Tn = Ts
            else:
                if method == "bdf2":
                    a_dt = 1.5 * Cu / dt
                    rhs = Cu * (2.0 * T[u] - 0.5 * T_prev[u]) / dt
                else:
                    a_dt = Cu / dt
                    rhs = Cu * T[u] / dt
                Tn, it = self._newton(Tn, Q, a_dt, rhs, tol, max_iter)
                total_it += it
            P_ext = self._external_power(Tn, Q)
            E_ext += 0.5 * (P_ext + P_ext_prev) * dt
            P_ext_prev = P_ext
            E_heater += dt * sum(h.power for h in self.heaters if h.state)
            E_stored += float(np.sum(Cu * (Tn[u] - T[u])))
            T_prev, T = T, Tn
            if (n + 1) % save_every == 0 or n == nsteps - 1:
                times.append(t_new)
                hist.append(T.copy())
                for k, h in enumerate(self.heaters):
                    hstate[h.node + f"#{k}"].append(h.state)
            if progress is not None and n % 200 == 0:
                progress((n + 1) / nsteps)
        Tarr = np.array(hist)
        stored = E_stored if variable_C else float(np.sum(self.C[u] * (Tarr[-1, u] - Tarr[0, u])))
        energy = dict(stored_J=stored, external_in_J=E_ext, heater_J=E_heater,
                      imbalance_J=stored - E_ext)
        scale = max(abs(stored), abs(E_ext), 1e-12)
        energy["relative_imbalance"] = abs(stored - E_ext) / scale
        return TransientResult(np.array(times), Tarr, list(self.names),
                               {k: np.array(v) for k, v in hstate.items()}, energy, total_it)

    def _external_power(self, T: np.ndarray, Q: np.ndarray) -> float:
        """Total power entering the non-boundary sub-network (loads + flow from boundaries)."""
        u, b = self.uidx, self.bidx
        P = float(np.sum(Q[u]))
        if b.size:
            Gub = self.G[np.ix_(u, b)]
            Rub = self.R[np.ix_(u, b)]
            P += float(np.sum(Gub * (T[b][None, :] - T[u][:, None])))
            P += float(SIGMA * np.sum(Rub * (T[b][None, :] ** 4 - T[u][:, None] ** 4)))
        return P
