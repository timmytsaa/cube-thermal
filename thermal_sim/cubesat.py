"""CubeSat orbital thermal model (multi-node).

Nodes
  * 6 external panels (+X..-Z), each one diffusion node (panel + solar cells), radiating to
    deep space from the outer side and into the internal enclosure from the inner side.
  * N internal components (electronics stack, battery, payload ...), each a diffusion node,
    conductively mounted to selected panels and radiatively coupled through the interior.
Couplings
  * panel-panel edge conductance (frame / rails / screws), user value G_edge
  * component-panel mounting conductance (split equally over its mount faces)
  * interior grey-body enclosure solved with the radiosity method (exact for the assumed
    view factors: empty-box factors from Howell C-11/C-14, components seen as convex bodies)
Loads
  * absorbed solar + albedo (alpha) and Earth IR (eps) from environment.orbital_face_fluxes
  * electrical power produced by solar cells removed from the panel (eta * packing * solar)
  * component dissipation and thermostatic heaters
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np

from .constants import KELVIN, T_SPACE
from .environment import ENV_PRESETS, EnvironmentCase, EarthCapIntegrator, PeriodicTable, orbital_face_fluxes
from .materials import COATINGS, MATERIALS
from .network import ThermalNetwork, TransientResult
from .orbit import CircularOrbit
from .viewfactors import FACE_NAMES, FACE_NORMALS, FACE_AXIS, box_face_dims, box_view_factors, grey_enclosure_exchange

CUBESAT_SIZES = {  # (short, short, long) [m], CDS rev.14 envelope values
    "1U": (0.100, 0.100, 0.1135),
    "1.5U": (0.100, 0.100, 0.1702),
    "2U": (0.100, 0.100, 0.227),
    "3U": (0.100, 0.100, 0.3405),
    "6U": (0.100, 0.2263, 0.366),
    "12U": (0.2263, 0.2263, 0.366),
}


@dataclass
class FaceSpec:
    coating: str = "Black anodized Al"
    solar_cell_fraction: float = 0.0       # packing factor of solar cells on the face [-]


@dataclass
class ComponentSpec:
    name: str
    mass: float                     # [kg]
    cp: float                       # [J/kg/K]
    power: float = 0.0              # dissipation [W]
    G_mount: float = 0.2            # total mounting conductance to structure [W/K]
    mount_faces: Optional[List[str]] = None   # default: the four faces parallel to the long axis
    area: float = 0.02              # radiating surface area [m^2]
    emissivity: float = 0.85
    heater_power: float = 0.0       # [W]
    heater_on_C: float = 0.0
    heater_off_C: float = 5.0
    T_min_C: float = -20.0          # allowable range (for reporting)
    T_max_C: float = 60.0


def default_components() -> List[ComponentSpec]:
    return [
        ComponentSpec("Electronics stack", 0.80, 900.0, power=1.5, G_mount=0.30, area=0.06,
                      T_min_C=-30, T_max_C=70),
        ComponentSpec("Battery", 0.25, 1000.0, power=0.2, G_mount=0.10, area=0.02,
                      heater_power=0.6, heater_on_C=2.0, heater_off_C=6.0, T_min_C=0, T_max_C=45),
        ComponentSpec("Payload", 0.60, 900.0, power=1.0, G_mount=0.20, area=0.05,
                      T_min_C=-20, T_max_C=50),
    ]


def default_faces(long_axis: str = "Z") -> Dict[str, FaceSpec]:
    faces = {}
    for f in FACE_NAMES:
        if f[1] == long_axis:   # small end faces
            faces[f] = FaceSpec("Black anodized Al", 0.0)
        else:
            faces[f] = FaceSpec("Black anodized Al", 0.6)
    return faces


@dataclass
class CubeSatConfig:
    name: str = "3U CubeSat"
    size: str = "3U"
    dims: Optional[List[float]] = None          # custom (Lx, Ly, Lz) [m]; overrides size
    long_axis: str = "Z"                        # body axis along the long dimension
    panel_material: str = "Al 6061-T6"
    panel_thickness: float = 0.0016             # [m]
    panel_extra_areal_mass: float = 1.2         # PCB + cells + adhesive [kg/m^2]
    panel_extra_cp: float = 900.0
    eps_internal: float = 0.80                  # emittance of panel inner surfaces
    G_edge: float = 0.30                        # panel-to-panel conductance per shared edge [W/K]
    cell_efficiency: float = 0.28
    faces: Dict[str, FaceSpec] = field(default_factory=default_faces)
    components: List[ComponentSpec] = field(default_factory=default_components)
    # orbit / environment
    altitude_km: float = 500.0
    beta_deg: float = 30.0
    attitude: str = "nadir"
    env_case: str = "nominal"
    solar_flux: Optional[float] = None          # overrides of the env preset
    albedo: Optional[float] = None
    earth_ir: Optional[float] = None
    # simulation
    n_orbits: int = 6
    dt: float = 20.0
    method: str = "bdf2"
    init: str = "steady"                        # 'steady' (orbit-average) or a temperature in degC
    flux_steps: int = 360

    # ---------------------------------------------------------------- helpers
    def dimensions(self) -> np.ndarray:
        if self.dims:
            return np.array(self.dims, float)
        a, b, c = CUBESAT_SIZES[self.size]
        L = {"X": [c, a, b], "Y": [a, c, b], "Z": [a, b, c]}[self.long_axis]
        return np.array(L, float)

    def environment(self) -> EnvironmentCase:
        env = copy.copy(ENV_PRESETS[self.env_case])
        if self.solar_flux is not None:
            env.solar_flux = self.solar_flux
        if self.albedo is not None:
            env.albedo = self.albedo
        if self.earth_ir is not None:
            env.earth_ir = self.earth_ir
        return env

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CubeSatConfig":
        d = dict(d)
        if "faces" in d:
            d["faces"] = {k: FaceSpec(**v) for k, v in d["faces"].items()}
        if "components" in d:
            d["components"] = [ComponentSpec(**c) for c in d["components"]]
        return cls(**d)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CubeSatConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class CubeSatResult:
    config: CubeSatConfig
    network: ThermalNetwork
    transient: TransientResult
    fluxes: dict
    absorbed: np.ndarray            # [n_steps, 6] absorbed external power per face [W]
    electrical: np.ndarray          # [n_steps] electrical power generated [W]
    orbit: CircularOrbit
    face_props: dict
    T_steady: np.ndarray

    @property
    def period(self):
        return self.orbit.period

    def last_orbit(self) -> TransientResult:
        return self.transient.window(self.transient.t[-1] - self.period)

    def summary_table(self):
        lo = self.last_orbit()
        s = lo.summary([n for n in self.network.names if n != "SPACE"])
        lim = {c.name: (c.T_min_C, c.T_max_C) for c in self.config.components}
        rows = []
        for n, v in s.items():
            tmin, tmax = lim.get(n, (None, None))
            ok = None if tmin is None else (v["min"] >= tmin and v["max"] <= tmax)
            rows.append(dict(node=n, min=v["min"], max=v["max"], mean=v["mean"],
                             limit_min=tmin, limit_max=tmax, within_limits=ok))
        return rows

    def periodic_convergence(self) -> float:
        """Max |T(last orbit) - T(previous orbit)| [K] at matching orbit phase."""
        tr = self.transient
        P = self.period
        t_end = tr.t[-1]
        if t_end < 2 * P - 1e-6:
            return float("nan")
        a = tr.t >= t_end - P - 1e-6
        Tl = tr.T[a]
        Tp = np.array([np.interp(tr.t[a] - P, tr.t, tr.T[:, j]) for j in range(tr.T.shape[1])]).T
        return float(np.abs(Tl - Tp).max())


def build_cubesat_network(cfg: CubeSatConfig, fluxes: dict | None = None):
    """Create the thermal network and the orbit-periodic load table."""
    L = cfg.dimensions()
    A = box_face_dims(L)
    mat = MATERIALS[cfg.panel_material]
    env = cfg.environment()
    orbit = CircularOrbit(cfg.altitude_km * 1e3, np.radians(cfg.beta_deg))
    if fluxes is None:
        n_steps = max(cfg.flux_steps, int(np.ceil(orbit.period / cfg.dt)))
        fluxes = orbital_face_fluxes(orbit, cfg.attitude, FACE_NORMALS, env, n_steps=n_steps)

    net = ThermalNetwork(cfg.name)
    net.add_boundary("SPACE", T_SPACE)
    alpha = np.zeros(6)
    eps = np.zeros(6)
    pk = np.zeros(6)
    for k, f in enumerate(FACE_NAMES):
        fs = cfg.faces[f]
        c = COATINGS[fs.coating]
        cell = COATINGS["GaAs solar cell (w/ coverglass)"]
        p = float(np.clip(fs.solar_cell_fraction, 0, 1))
        alpha[k] = p * cell.alpha + (1 - p) * c.alpha
        eps[k] = p * cell.eps + (1 - p) * c.eps
        pk[k] = p
        C = A[k] * (mat.rho * mat.cp * cfg.panel_thickness + cfg.panel_extra_areal_mass * cfg.panel_extra_cp)
        net.add_node(f, C, 293.15)
        net.add_radiation(f, "SPACE", eps[k] * A[k])

    # panel-panel edges (adjacent faces only)
    for i in range(6):
        for j in range(i + 1, 6):
            if FACE_AXIS[i] != FACE_AXIS[j]:
                net.add_conductor(FACE_NAMES[i], FACE_NAMES[j], cfg.G_edge)

    # components
    long_idx = {"X": 0, "Y": 1, "Z": 2}[cfg.long_axis] if not cfg.dims else int(np.argmax(L))
    side_faces = [f for k, f in enumerate(FACE_NAMES) if FACE_AXIS[k] != long_idx]
    for c in cfg.components:
        net.add_node(c.name, c.mass * c.cp, 293.15, Q=c.power)
        mf = c.mount_faces or side_faces
        for f in mf:
            net.add_conductor(c.name, f, c.G_mount / len(mf))
        if c.heater_power > 0:
            net.add_heater(c.name, c.heater_power, c.heater_on_C, c.heater_off_C)

    # interior grey enclosure: 6 panel inner faces + components
    Aw = A.sum()
    Ac = np.array([c.area for c in cfg.components])
    if Ac.sum() >= Aw:
        Ac *= 0.95 * Aw / Ac.sum()
    s = Ac.sum() / Aw
    nC = len(cfg.components)
    n = 6 + nC
    F = np.zeros((n, n))
    F[:6, :6] = box_view_factors(L) * (1 - s)
    for ci in range(nC):
        F[:6, 6 + ci] = Ac[ci] / Aw
        F[6 + ci, :6] = A / Aw
    areas = np.concatenate([A, Ac])
    emis = np.concatenate([np.full(6, cfg.eps_internal), [c.emissivity for c in cfg.components]])
    Rx = grey_enclosure_exchange(areas, emis, F)
    names = FACE_NAMES + [c.name for c in cfg.components]
    for i in range(n):
        for j in range(i + 1, n):
            if Rx[i, j] > 1e-12:
                net.add_radiation(names[i], names[j], Rx[i, j])

    # external loads (orbit periodic)
    absorbed = A[None, :] * (alpha[None, :] * (fluxes["solar"] + fluxes["albedo"]) + eps[None, :] * fluxes["ir"])
    elec = A[None, :] * cfg.cell_efficiency * pk[None, :] * fluxes["solar"]
    net_abs = absorbed - elec
    table = PeriodicTable(fluxes["t"], net_abs, orbit.period)
    net.finalize()
    idx = np.array([net.idx(f) for f in FACE_NAMES])
    N = net.N

    def orbital_load(t, T, _table=table, _idx=idx, _N=N):
        q = np.zeros(_N)
        q[_idx] = _table(t)
        return q

    net.add_load_function(orbital_load)
    net.meta.update(dict(table=table, face_index=idx, alpha=alpha, eps=eps, packing=pk, areas=A,
                         interior_F=F, interior_R=Rx))
    face_props = dict(alpha=alpha, eps=eps, packing=pk, area=A, dims=L)
    return net, orbit, fluxes, absorbed, elec.sum(1), face_props


def simulate_cubesat(cfg: CubeSatConfig, progress=None) -> CubeSatResult:
    net, orbit, fluxes, absorbed, elec, props = build_cubesat_network(cfg)
    P = orbit.period
    # orbit-average steady state as initial condition (speeds up convergence to periodic state)
    Qavg = net.Qconst.copy()
    Qavg[net.meta["face_index"]] += net.meta["table"].mean()
    T_ss = net.steady_state(loads=Qavg, run_hooks=False)
    if isinstance(cfg.init, str) and cfg.init == "steady":
        T0 = T_ss.copy()
    else:
        T0 = np.full(net.N, float(cfg.init) + KELVIN)
        T0[net.bidx] = T_SPACE
    nsteps = int(np.ceil(cfg.n_orbits * P / cfg.dt))
    dt = cfg.n_orbits * P / nsteps
    tr = net.transient(cfg.n_orbits * P, dt, T_init=T0, method=cfg.method, progress=progress)
    return CubeSatResult(cfg, net, tr, fluxes, absorbed, elec, orbit, props, T_ss)
