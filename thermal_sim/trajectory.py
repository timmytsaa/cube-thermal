"""2-DOF point-mass ascent trajectory of a (sounding) rocket in a vertical plane.

State: downrange x, altitude z, velocities vx, vz, mass m.  Flat Earth, inverse-square gravity,
USSA-1976 atmosphere, drag D = 0.5 rho V^2 Cd(M) A_ref, thrust along the velocity vector
(gravity turn) after leaving the launch rail.  RK4 with fixed step.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np

from .atmosphere import atmosphere
from .constants import G0, R_EARTH

DEFAULT_CD = [[0.0, 0.40], [0.6, 0.40], [0.8, 0.42], [0.9, 0.48], [1.0, 0.60], [1.1, 0.62], [1.2, 0.60],
              [1.5, 0.52], [2.0, 0.42], [3.0, 0.33], [5.0, 0.27], [10.0, 0.25]]


@dataclass
class RocketConfig:
    name: str = "Sounding rocket"
    diameter: float = 0.16             # [m]
    dry_mass: float = 30.0             # [kg]
    propellant_mass: float = 30.0      # [kg]
    thrust: float = 3500.0             # constant thrust [N] (ignored if thrust_curve given)
    burn_time: float = 20.0            # [s]
    thrust_curve: Optional[List[List[float]]] = None   # [[t, F], ...]
    cd_table: List[List[float]] = field(default_factory=lambda: [list(r) for r in DEFAULT_CD])
    launch_elevation_deg: float = 85.0
    rail_length: float = 6.0           # [m]
    launch_altitude: float = 0.0       # [m]
    dt: float = 0.02                   # [s]
    t_max: float = 600.0               # [s]
    stop_at: str = "apogee"            # 'apogee' | 'ground'
    drag: bool = True
    inverse_square_gravity: bool = True

    def to_dict(self):
        return asdict(self)

    @property
    def ref_area(self):
        return np.pi * self.diameter ** 2 / 4

    def thrust_at(self, t: float) -> float:
        if self.thrust_curve:
            c = np.asarray(self.thrust_curve, float)
            if t < c[0, 0] or t > c[-1, 0]:
                return 0.0
            return float(np.interp(t, c[:, 0], c[:, 1]))
        return self.thrust if 0.0 <= t < self.burn_time else 0.0

    def total_impulse(self) -> float:
        if self.thrust_curve:
            c = np.asarray(self.thrust_curve, float)
            return float(np.trapezoid(c[:, 1], c[:, 0]))
        return self.thrust * self.burn_time

    def isp(self) -> float:
        return self.total_impulse() / (self.propellant_mass * G0)

    def cd(self, M: float) -> float:
        c = np.asarray(self.cd_table, float)
        return float(np.interp(M, c[:, 0], c[:, 1]))


@dataclass
class Trajectory:
    t: np.ndarray
    x: np.ndarray
    z: np.ndarray
    vx: np.ndarray
    vz: np.ndarray
    m: np.ndarray
    V: np.ndarray
    mach: np.ndarray
    qdyn: np.ndarray
    thrust: np.ndarray
    drag: np.ndarray
    accel: np.ndarray

    def state_at(self, t: float) -> dict:
        tt = min(max(t, self.t[0]), self.t[-1])
        return dict(z=float(np.interp(tt, self.t, self.z)), V=float(np.interp(tt, self.t, self.V)),
                    mach=float(np.interp(tt, self.t, self.mach)))

    @property
    def apogee(self) -> float:
        return float(self.z.max())

    def burnout_index(self, burn_time: float) -> int:
        return int(np.searchsorted(self.t, burn_time))


def trajectory_from_table(t, z, mach=None, V=None) -> Trajectory:
    """Prescribed (measured) trajectory: time [s], altitude [m] and either Mach number or speed [m/s].

    The missing one of Mach / speed is computed from the US Standard Atmosphere 1976 sound speed.
    Use it to drive the aero-heating model with flight data instead of the 2-DOF simulation.
    """
    t = np.asarray(t, float)
    z = np.asarray(z, float)
    if (mach is None) == (V is None):
        raise ValueError("give exactly one of mach or V")
    atm = [atmosphere(float(zz)) for zz in z]
    a = np.array([s["a"] for s in atm])
    rho = np.array([s["rho"] for s in atm])
    if V is None:
        mach = np.asarray(mach, float)
        V = mach * a
    else:
        V = np.asarray(V, float)
        mach = V / a
    zero = np.zeros_like(t)
    vz = np.gradient(z, t) if t.size > 1 else zero
    vx = np.sqrt(np.maximum(V * V - vz * vz, 0.0))
    return Trajectory(t=t, x=np.concatenate([[0.0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) * np.diff(t))]), z=z,
                      vx=vx, vz=vz, m=zero.copy(), V=V, mach=mach, qdyn=0.5 * rho * V * V, thrust=zero.copy(),
                      drag=zero.copy(), accel=np.gradient(V, t) if t.size > 1 else zero.copy())


def simulate_trajectory(cfg: RocketConfig) -> Trajectory:
    I_tot = cfg.total_impulse()
    mdot_per_N = cfg.propellant_mass / I_tot if I_tot > 0 else 0.0
    el = np.radians(cfg.launch_elevation_deg)
    u_rail = np.array([np.cos(el), np.sin(el)])
    A = cfg.ref_area

    def deriv(t, y):
        x, z, vx, vz, m = y
        V = np.hypot(vx, vz)
        F = cfg.thrust_at(t)
        mdot = -F * mdot_per_N
        dist = np.hypot(x, z - cfg.launch_altitude)
        if dist < cfg.rail_length and vz >= 0:
            u = u_rail
        else:
            u = np.array([vx, vz]) / V if V > 1e-6 else u_rail
        atm = atmosphere(z)
        D = 0.5 * atm["rho"] * V * V * cfg.cd(V / atm["a"]) * A if cfg.drag else 0.0
        g = G0 * (R_EARTH / (R_EARTH + z)) ** 2 if cfg.inverse_square_gravity else G0
        ax = (F - D) * u[0] / m
        az = (F - D) * u[1] / m - g
        if dist < cfg.rail_length and vz >= 0:
            # on the rail: motion constrained along the rail (gravity component along rail)
            a_par = (F - D) / m - g * np.sin(el)
            if a_par < 0 and V < 1e-6:
                a_par = 0.0
            ax, az = a_par * u_rail
        return np.array([vx, vz, ax, az, mdot])

    y = np.array([0.0, cfg.launch_altitude, 0.0, 0.0, cfg.dry_mass + cfg.propellant_mass])
    t = 0.0
    rows = [np.concatenate([[t], y])]
    # thrust discontinuities: steps are shortened to end exactly on them and the thrust inside
    # such a step is evaluated from the left (keeps RK4 4th-order accurate across burnout)
    if cfg.thrust_curve:
        events = sorted({float(r[0]) for r in cfg.thrust_curve})
    else:
        events = [0.0, float(cfg.burn_time)]
    while t < cfg.t_max:
        dt = cfg.dt
        left = np.inf
        for te in events:
            if t + 1e-9 < te <= t + dt + 1e-9:
                dt = te - t
                left = te - 1e-9
                break
        f_ = (lambda tt, yy: deriv(min(tt, left), yy))
        k1 = f_(t, y)
        k2 = f_(t + dt / 2, y + dt / 2 * k1)
        k3 = f_(t + dt / 2, y + dt / 2 * k2)
        k4 = f_(t + dt, y + dt * k3)
        y_new = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y_new[4] = max(y_new[4], cfg.dry_mass)
        t = t + dt if left == np.inf else left + 1e-9
        if cfg.stop_at == "apogee" and t > cfg.burn_time and y_new[3] < 0 <= y[3]:
            # linear interpolation to the apogee
            f = y[3] / (y[3] - y_new[3])
            y_ap = y + f * (y_new - y)
            rows.append(np.concatenate([[t - dt + f * dt], y_ap]))
            break
        if cfg.stop_at == "ground" and y_new[1] < cfg.launch_altitude and t > 1.0:
            break
        y = y_new
        rows.append(np.concatenate([[t], y]))
    R = np.array(rows)
    tt, x, z, vx, vz, m = R.T
    V = np.hypot(vx, vz)
    a_s = np.array([atmosphere(zi)["a"] for zi in z])
    rho = np.array([atmosphere(zi)["rho"] for zi in z])
    M = V / a_s
    q = 0.5 * rho * V * V
    Th = np.array([cfg.thrust_at(ti) for ti in tt])
    D = np.array([0.5 * r * v * v * cfg.cd(mm) * A for r, v, mm in zip(rho, V, M)]) if cfg.drag else 0 * V
    acc = np.gradient(V, tt) if len(tt) > 2 else 0 * V
    return Trajectory(tt, x, z, vx, vz, m, V, M, q, Th, D, acc)


def ideal_vertical_solution(m0: float, mf: float, thrust: float, burn_time: float, g: float = G0):
    """Analytic burnout velocity, burnout altitude and apogee for vertical flight,
    constant thrust and mass flow, constant gravity, no drag."""
    mdot = (m0 - mf) / burn_time
    ve = thrust / mdot
    tb = burn_time
    u = 1 - mdot * tb / m0
    vb = -ve * np.log(u) - g * tb
    hb = ve * ((m0 / mdot) * u * np.log(u) + tb) - 0.5 * g * tb * tb
    return dict(v_burnout=vb, h_burnout=hb, apogee=hb + vb * vb / (2 * g), ve=ve)
