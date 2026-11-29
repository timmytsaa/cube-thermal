"""Rocket ascent thermal model: trajectory -> aerodynamic heating -> 1-D walls -> payload bay.

Each heating station (nose stagnation point, nose cone, body tube, ...) is a 1-D multilayer
wall (wall.add_wall).  The outer surface node receives
    q_aero = h(t, T_w) * (T_r(t) - T_w)       (convective link to a recovery-temperature node)
    q_sun  = alpha * S * f_sun                 (optional)
    q_rad  = eps * sigma * [F_e (T_E^4 - T_w^4) + (1 - F_e)(T_sky^4 - T_w^4)]
The inner surface is adiabatic (conservative maximum wall temperature) or radiatively /
convectively coupled to a lumped payload (avionics, CubeSat in a dispenser ...).
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np

from .aeroheating import ConeTable, HeatingStation
from .atmosphere import atmosphere
from .constants import KELVIN, SIGMA, SOLAR_CONSTANT, T_SPACE
from .network import ThermalNetwork, TransientResult
from .trajectory import RocketConfig, Trajectory, simulate_trajectory
from .wall import Layer, add_wall


@dataclass
class WallStation:
    name: str
    kind: str = "cylinder"                  # 'stagnation' | 'cone' | 'cylinder'
    x: float = 1.0                          # running length from nose tip [m]
    nose_radius: float = 0.005              # [m]
    cone_half_angle_deg: float = 10.0
    regime: str = "auto"
    Re_transition: float = 5e5
    layers: List[Layer] = field(default_factory=lambda: [Layer("Al 6061-T6", 0.0025, 8)])
    area: float = 0.25                      # wall area represented by this station [m^2]
    eps_out: float = 0.85
    alpha_out: float = 0.60
    inner: str = "adiabatic"                # 'adiabatic' | 'payload'
    eps_in: float = 0.8
    T_max_C: float = 150.0                  # allowable (e.g. resin Tg, adhesive, Al strength)

    def heating(self) -> HeatingStation:
        return HeatingStation(self.name, self.kind, self.x, self.nose_radius, self.cone_half_angle_deg,
                              self.regime, self.Re_transition)


def default_stations() -> List[WallStation]:
    return [
        WallStation("Nose tip (stagnation)", "stagnation", nose_radius=0.008,
                    layers=[Layer("Stainless 304", 0.004, 10)], area=0.002, eps_out=0.6, T_max_C=800),
        WallStation("Nose cone (x=0.30 m)", "cone", x=0.30, cone_half_angle_deg=10.0,
                    layers=[Layer("GFRP / fiberglass", 0.003, 8)], area=0.12, eps_out=0.85, T_max_C=120),
        WallStation("Payload bay (x=1.0 m)", "cylinder", x=1.0,
                    layers=[Layer("Al 6061-T6", 0.0025, 6)], area=0.25, inner="payload", T_max_C=150),
        WallStation("Aft body (x=2.5 m)", "cylinder", x=2.5,
                    layers=[Layer("CFRP (through-thickness)", 0.003, 6)], area=0.6, T_max_C=120),
    ]


@dataclass
class PayloadSpec:
    name: str = "Payload (avionics / CubeSat)"
    mass: float = 4.0
    cp: float = 900.0
    power: float = 10.0
    area: float = 0.20
    emissivity: float = 0.85
    G_mount: float = 0.5                    # conduction to the payload-bay wall inner surface [W/K]
    h_conv_sl: float = 3.0                  # internal natural convection at sea-level pressure [W/m^2/K]
    T_max_C: float = 60.0


@dataclass
class RocketThermalConfig:
    rocket: RocketConfig = field(default_factory=RocketConfig)
    stations: List[WallStation] = field(default_factory=default_stations)
    payload: PayloadSpec = field(default_factory=PayloadSpec)
    T_initial_C: float = 25.0
    earth_view_factor: float = 0.5
    T_earth: float = 255.0
    solar: bool = True
    solar_factor: float = 1.0 / math.pi    # orientation-averaged projected-area factor of a cylinder
    dt: float = 0.05
    post_flight_s: float = 60.0            # extra time after trajectory end (no aero heating)
    method: str = "bdf2"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = copy.deepcopy(d)
        rk = RocketConfig(**d.pop("rocket", {}))
        st = []
        for s in d.pop("stations", []):
            s["layers"] = [Layer(**l) for l in s.get("layers", [])]
            st.append(WallStation(**s))
        pl = PayloadSpec(**d.pop("payload", {}))
        return cls(rocket=rk, stations=st or default_stations(), payload=pl, **d)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class RocketThermalResult:
    config: RocketThermalConfig
    trajectory: Trajectory
    network: ThermalNetwork
    transient: TransientResult
    station_nodes: dict
    heat_history: dict

    def summary_table(self):
        rows = []
        for st in self.config.stations:
            sn = self.station_nodes[st.name]
            Tout = self.transient.T_C(sn["out"])
            Tin = self.transient.T_C(sn["in"])
            hh = self.heat_history[st.name]
            rows.append(dict(node=st.name, T_out_max=float(Tout.max()), T_in_max=float(Tin.max()),
                             q_max_kW=float(np.max(hh["q"]) / 1e3), T_r_max=float(np.nanmax(hh["T_r"]) - KELVIN),
                             limit_max=st.T_max_C, within_limits=bool(Tout.max() <= st.T_max_C)))
        p = self.config.payload
        Tp = self.transient.T_C(p.name)
        rows.append(dict(node=p.name, T_out_max=float(Tp.max()), T_in_max=float(Tp.min()), q_max_kW=None,
                         T_r_max=None, limit_max=p.T_max_C, within_limits=bool(Tp.max() <= p.T_max_C)))
        return rows


def build_rocket_network(cfg: RocketThermalConfig, traj: Trajectory):
    T0 = cfg.T_initial_C + KELVIN
    net = ThermalNetwork("rocket")
    net.add_boundary("EARTH", cfg.T_earth)
    net.add_boundary("SKY", T_SPACE)
    p = cfg.payload
    net.add_node(p.name, p.mass * p.cp, T0, Q=p.power)
    station_nodes = {}
    t_end_traj = traj.t[-1]
    for st in cfg.stations:
        out, inn, cells, xs = add_wall(net, st.name, st.layers, st.area, T0)
        rec = f"{st.name}.T_recovery"
        net.add_boundary(rec, T0)
        net.add_conductor(out, rec, 1e-12)  # placeholder; overwritten by the hook
        F = cfg.earth_view_factor
        net.add_radiation(out, "EARTH", st.eps_out * st.area * F)
        net.add_radiation(out, "SKY", st.eps_out * st.area * (1 - F))
        if st.inner == "payload":
            Ap, Aw = min(p.area, st.area), st.area
            R = Ap / (1 / p.emissivity + (Ap / Aw) * (1 / st.eps_in - 1))
            net.add_radiation(inn, p.name, R)
            net.add_conductor(inn, p.name, p.G_mount)
        station_nodes[st.name] = dict(out=out, inn=inn, cells=cells, x=xs, rec=rec,
                                      heating=st.heating(),
                                      cone=ConeTable(math.radians(st.cone_half_angle_deg)) if st.kind == "cone" else None)
        station_nodes[st.name]["in"] = inn
    net.finalize()

    hist = {st.name: dict(t=[], h=[], T_r=[]) for st in cfg.stations}
    solar_vec = np.zeros(net.N)
    if cfg.solar:
        for st in cfg.stations:
            solar_vec[net.idx(station_nodes[st.name]["out"])] = st.alpha_out * SOLAR_CONSTANT * cfg.solar_factor * st.area

    def aero_hook(nt: ThermalNetwork, t, T):
        flying = t <= t_end_traj
        s = traj.state_at(t)
        atm = atmosphere(s["z"])
        for st in cfg.stations:
            sn = station_nodes[st.name]
            io = nt.idx(sn["out"])
            if flying and s["V"] > 0.5:
                h, Tr, _ = sn["heating"].heat_transfer(s["z"], s["V"], float(T[io]), sn["cone"])
            else:
                h, Tr = 0.0, float(T[io])
            nt.set_conductor(sn["out"], sn["rec"], max(h, 1e-12) * st.area)
            nt.set_boundary_temperature(sn["rec"], Tr)
            hist[st.name]["t"].append(t)
            hist[st.name]["h"].append(h)
            hist[st.name]["T_r"].append(Tr)
            if st.inner == "payload":
                hc = p.h_conv_sl * math.sqrt(max(atm["p"], 0.0) / 101325.0) if flying else 0.0
                nt.set_conductor(sn["inn"], p.name, p.G_mount + hc * min(p.area, st.area))

    net.add_hook(aero_hook)
    if cfg.solar:
        net.add_load_function(lambda t, T, _v=solar_vec: _v)
    return net, station_nodes, hist


def simulate_rocket(cfg: RocketThermalConfig, traj: Optional[Trajectory] = None, progress=None) -> RocketThermalResult:
    traj = traj or simulate_trajectory(cfg.rocket)
    net, station_nodes, hist = build_rocket_network(cfg, traj)
    t_end = traj.t[-1] + cfg.post_flight_s
    tr = net.transient(t_end, cfg.dt, t_start=float(traj.t[0]), method=cfg.method, progress=progress)
    # hook history -> arrays aligned to the saved time grid (hooks are called once per step + once at t0)
    heat = {}
    for st in cfg.stations:
        hh = hist[st.name]
        t = np.array(hh["t"])
        h = np.interp(tr.t, t, np.array(hh["h"]))
        Tr = np.interp(tr.t, t, np.array(hh["T_r"]))
        Tw = tr.T_K(station_nodes[st.name]["out"])
        flying = tr.t <= traj.t[-1] + 1e-9
        q = np.where(flying, h * (Tr - Tw), 0.0)
        heat[st.name] = dict(h=np.where(flying, h, 0.0), T_r=np.where(flying, Tr, np.nan), q=q)
    return RocketThermalResult(cfg, traj, net, tr, station_nodes, heat)
