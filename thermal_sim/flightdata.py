"""Validation against measured flight data.

NASA TN D-888 (C. B. Rumsey & D. B. Lee, Langley; written at NACA in 1956, published 1961):
"Measurements of aerodynamic heat transfer and boundary-layer transition on a 15 deg cone in free
flight at supersonic Mach numbers up to 5.2".  Three-stage rocket-propelled model launched from
Wallops Island; 15 deg total-angle (7.5 deg half-angle) sharp cone, 31 in long, spun Inconel skin
about 0.027 in thick, thermocouples spot-welded to the inside surface.  Measured skin temperatures
at nine stations up to t = 23.4 s (Mach 5.2) when the telemeter failed.

The digitized curves live in data/nasa_tn_d888/ (see the README there for the method and the
digitizing uncertainty).  The report is a U.S. Government work (public domain).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import numpy as np

from .constants import KELVIN

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "nasa_tn_d888")
INCH = 0.0254
REFERENCE = ("C. B. Rumsey, D. B. Lee, NASA TN D-888, 1961: free-flight skin temperatures on a 15° cone, "
             "Figs. 2–4(a) digitized")


def _read(path):
    with open(path, encoding="utf-8") as f:
        rows = [r for r in f if not r.startswith("#")]
    rd = csv.DictReader(rows)
    out = {k: [] for k in rd.fieldnames}
    for r in rd:
        for k, v in r.items():
            out[k].append(float(v) if v not in ("", None) else np.nan)
    return {k: np.array(v) for k, v in out.items()}


def load_d888(data_dir: str = DATA_DIR):
    """Return (trajectory dict, skin-temperature dict) from the digitized CSV files."""
    return _read(os.path.join(data_dir, "trajectory.csv")), _read(os.path.join(data_dir, "skin_temperature.csv"))


@dataclass
class D888Result:
    t: np.ndarray
    model_C: dict          # station -> model inner-skin temperature [degC] on t
    meas_t: np.ndarray
    meas_C: dict           # station -> measured [degC] (NaN where not digitized)
    stats: dict            # station -> dict(mean, rms, max_abs, n, rise_meas)
    traj: dict
    regimes: dict
    t0: float
    T0_C: float


def simulate_d888(t0: float = 14.0, t1: float = 23.3, dt: float = 0.01, eps: float = 0.3,
                  skin_in: float = 0.027, data_dir: str = DATA_DIR) -> D888Result:
    """Drive the aero-heating + wall model with the measured trajectory and compare skin temperatures.

    Model set-up follows the report: sharp 7.5 deg half-angle cone, Inconel skin 0.027 in, emissivity 0.3,
    station 6.5 in laminar and station 29 in turbulent (as identified from the measured heat-transfer
    coefficients), no solar load, inner surface adiabatic.  Initial temperature = measured value at t0.
    """
    from .rocket import RocketThermalConfig, WallStation, simulate_rocket
    from .trajectory import trajectory_from_table
    from .wall import Layer

    tr, sk = load_d888(data_dir)
    m = (tr["time_s"] >= t0 - 1e-9) & (tr["time_s"] <= t1 + 1e-9)
    traj = trajectory_from_table(tr["time_s"][m], tr["altitude_m"][m], mach=tr["mach"][m])
    T0_C = float(np.interp(t0, sk["time_s"], sk["sta6.5_C"]))
    regimes = {"6.5": "laminar", "29": "turbulent"}
    stations = [WallStation(f"Station {s} in", "cone", x=float(s) * INCH, cone_half_angle_deg=7.5, regime=reg,
                            layers=[Layer("Inconel 600", skin_in * INCH, 4)], area=1.0, eps_out=eps, alpha_out=0.0,
                            inner="adiabatic", T_max_C=1000.0)
                for s, reg in regimes.items()]
    cfg = RocketThermalConfig(stations=stations, T_initial_C=T0_C, solar=False, dt=dt, post_flight_s=0.0)
    cfg.payload.power = 0.0
    res = simulate_rocket(cfg, traj)
    t = res.transient.t
    model = {s: res.transient.T_C(res.station_nodes[f"Station {s} in"]["in"]) for s in regimes}
    meas = {"6.5": sk["sta6.5_C"], "29": sk["sta29_C"]}
    stats = {}
    for s in regimes:
        ok = np.isfinite(meas[s]) & (sk["time_s"] >= t0) & (sk["time_s"] <= t1)
        tm = sk["time_s"][ok]
        Tm = meas[s][ok]
        d = np.interp(tm, t, model[s]) - Tm
        i = int(np.argmax(np.abs(d)))
        slope = float(np.gradient(Tm, tm)[i])
        late = tm >= 19.0
        stats[s] = dict(mean=float(d.mean()), rms=float(np.sqrt(np.mean(d * d))), max_abs=float(np.abs(d).max()),
                        n=int(ok.sum()), rise_meas=float(Tm.max() - T0_C), t_from=float(tm.min()),
                        t_to=float(tm.max()), t_max=float(tm[i]), slope_at_max=slope,
                        lag_equiv=float(d[i] / slope) if slope else float("nan"),
                        max_after19=float(np.abs(d[late]).max()) if late.any() else float("nan"))
    return D888Result(t, model, sk["time_s"], meas, stats,
                      dict(t=tr["time_s"], mach=tr["mach"], alt_m=tr["altitude_m"]), regimes, t0, T0_C)


def fig_d888(r: D888Result, fig=None):
    from . import plotting as P
    fig = fig or P.new_figure(10, 4.6)
    ax1, ax2 = fig.subplots(1, 2, width_ratios=[1.6, 1])
    cols = {"6.5": "#1f77b4", "29": "#d62728"}
    for s in r.model_C:
        lab = "層流" if r.regimes[s] == "laminar" else "紊流"
        ax1.plot(r.meas_t, r.meas_C[s], "o", ms=3.2, mfc="none", color=cols[s], label=f"量測 站 {s} in（{lab}）")
        ax1.plot(r.t, r.model_C[s], "-", lw=1.8, color=cols[s], label=f"模型 站 {s} in")
    ax1.set_xlim(r.t0 - 0.2, r.t[-1] + 0.2)
    ax1.set_xlabel("時間 t [s]")
    ax1.set_ylabel("內壁溫度 [°C]")
    ax1.set_title("NASA TN D-888 15° 圓錐自由飛行：Inconel 蒙皮溫度")
    ax1.legend(fontsize=8, loc="upper left")
    m = (r.traj["t"] >= r.t0 - 2) & (r.traj["t"] <= r.t[-1] + 1)
    ax2.plot(r.traj["t"][m], r.traj["mach"][m], color="0.2")
    ax2.set_xlabel("時間 t [s]")
    ax2.set_ylabel("Mach 數", color="0.2")
    ax2b = ax2.twinx()
    ax2b.plot(r.traj["t"][m], r.traj["alt_m"][m] / 1e3, color="#2ca02c", ls="--")
    ax2b.set_ylabel("高度 [km]", color="#2ca02c")
    ax2b.grid(False)
    ax2.set_title("量測彈道（輸入）")
    return fig
