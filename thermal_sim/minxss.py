"""Validation against MinXSS-1 on-orbit temperatures (measured telemetry, ISS orbit, Sun-pointed 3U CubeSat).

Source: J. P. Mason, B. Lamprecht, T. N. Woods, C. Downs, "CubeSat On-Orbit Temperature Comparison to
Thermal-Balance-Tuned-Model Predictions", J. Thermophysics and Heat Transfer (2018); draft "Rev4" hosted by
the NASA Small Spacecraft Systems Virtual Institute.  Fig. 18 states, for the cold case (beta ~ 1 deg) and the
hot case (beta ~ 75 deg), the measured on-orbit temperature range of each subsystem next to the authors'
thermal-balance-tuned Thermal Desktop prediction.  The numbers below are the labels printed in that figure.

This module builds the MinXSS-1 model in this program *without tuning to the flight data*: geometry, coatings,
heat loads and conductances come from the paper's appendix tables (Tables 6-11).  Assumptions that the paper
does not fix are listed in `ASSUMPTIONS`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

# measured on-orbit (green) and paper-model predicted (purple) ranges [degC], Mason et al. Fig. 18
FIG18 = {
    "cold": {"ADCS": dict(meas=(-4, 20), pred=(-6, 13)),
             "CDH/EPS/MoBo": dict(meas=(-1, 38), pred=(-6, 33)),
             "Battery": dict(meas=(10, 16), pred=(8, 11)),
             "X123 electronics": dict(meas=(6, 21), pred=(6, 23)),
             "Solar panel": dict(meas=(-42, 57), pred=(-71, 90))},
    "hot": {"ADCS": dict(meas=(18, 19), pred=(21, 23)),
            "CDH/EPS/MoBo": dict(meas=(18, 40), pred=(21, 43)),
            "Battery": dict(meas=(17, 21), pred=(14, 31)),
            "X123 electronics": dict(meas=(26, 32), pred=(33, 35)),
            "Solar panel": dict(meas=(41, 65), pred=(79, 91))},
}
CASE_BETA = {"cold": 1.0, "hot": 75.0}     # measured beta: ~1 deg (paper) and the 75 deg hot case
REFERENCE = ("J. P. Mason et al., 'CubeSat On-Orbit Temperature Comparison to Thermal-Balance-Tuned-Model "
             "Predictions', J. Thermophys. Heat Transf. 2018 (MinXSS-1), Fig. 18 & Tables 6–11")

ASSUMPTIONS = [
    "軸向對應：MinXSS +X（對日）→ 本程式 +Z；長軸 Z → 本程式 Y（軌道法向）；±Y 散熱面 → 本程式 ±X。",
    "高度 400 km（ISS 部署高度）；太陽常數 1361 W/m²、反照 0.3、地球紅外以 −23.15 °C 黑體（221.5 W/m²），同論文表 4。",
    "+X 機身太陽能板覆蓋 60%；電池板有效轉換效率 9%（論文：陣列可供約 21 W，日照期實際用電約 7 W → 28%×7/21）。",
    "展開式太陽能板未建模（其發電已計入內部功耗）；面板與板上結構合併為一個節點。",
    "相鄰面板導熱取 1.0 W/K（長邊 4-40 螺栓 0.26 W/K × 約 4 支，端板接合較弱）。",
    "EPS 1.2 W 只在日照期，以軌道平均計入；X123 TEC 取 1.9 W 定值（論文式 1 在 0–30 °C 間 1.74–2.37 W）；不含無線電發射。",
    "結構總質量約 1.2 kg（以 2.5 mm 鋁板＋1 kg/m² 附加質量表示）；內部表面為裸鋁 ε=0.04（表 10），內部輻射可忽略。",
]


DEFAULT_PARAMS = dict(rail_frac=0.0, G_edge=1.0, G_int_mult=1.0)
CAL_BOUNDS = dict(rail_frac=(0.0, 0.3), G_edge=(0.1, 3.0), G_int_mult=(0.3, 3.0))


def _rail_coating(base: str, f: float) -> str:
    """Register (once) a coating that is `base` with an area fraction f of black-anodized rails."""
    from .materials import COATINGS, Coating
    if f <= 0:
        return base
    name = f"{base} + {f * 100:.1f}% black-anodized rails"
    if name not in COATINGS:
        b, r = COATINGS[base], COATINGS["Black anodized Al"]
        COATINGS[name] = Coating(name, (1 - f) * b.alpha + f * 0.73, (1 - f) * b.eps + f * 0.86)  # Table 10 values
    return name


def minxss_config(case: str, params: dict | None = None, array_node: bool = False):
    from .cubesat import ComponentSpec, CubeSatConfig, FaceSpec
    from .orbit import eclipse_fraction
    from .constants import R_EARTH
    p = dict(DEFAULT_PARAMS, **(params or {}))
    beta = CASE_BETA[case]
    sun_frac = 1.0 - eclipse_fraction(400e3, np.radians(beta), R_EARTH)
    ag = "Silver Teflon (MinXSS tuned)"
    rail = lambda c: _rail_coating(c, p["rail_frac"])
    faces = {"+Z": FaceSpec(rail(ag), 0.0 if array_node else 0.6),           # MinXSS +X, body solar array
             "-Z": FaceSpec(rail("MinXSS -X (half Ag-Teflon, half bare Al)"), 0.0),
             "+X": FaceSpec(rail(ag), 0.0), "-X": FaceSpec(rail(ag), 0.0),    # MinXSS +/-Y radiators
             "+Y": FaceSpec(ag, 0.0),                                        # MinXSS +Z (ADCS end)
             "-Y": FaceSpec("Delrin", 0.0)}                                  # MinXSS -Z (antenna module)
    comps = [
        ComponentSpec("ADCS", 0.85, 963.0, 1.94, 0.84, ["+Y"], 0.02, 0.86, T_min_C=-20, T_max_C=60),
        ComponentSpec("CDH/EPS/MoBo", 0.45, 900.0, 0.224 + 0.09 + 1.2 * sun_frac, 0.13, ["+X", "-X", "+Z"], 0.04, 0.7,
                      T_min_C=-30, T_max_C=70),
        ComponentSpec("Battery", 0.25, 1012.0, 0.122 * sun_frac, 0.02, ["+X", "-X"], 0.01, 0.04,
                      heater_power=3.18, heater_on_C=5.0, heater_off_C=6.0, T_min_C=0, T_max_C=40),
        ComponentSpec("X123 detector head", 0.10, 900.0, 1.9, 1.07, ["-X"], 0.005, 0.04, T_min_C=-60, T_max_C=60),
        ComponentSpec("X123 electronics", 0.10, 900.0, 0.42, 0.105, ["-X"], 0.005, 0.04, T_min_C=-20, T_max_C=50),
        ComponentSpec("SPS/XP", 0.10, 963.0, 0.25, 0.105, ["-Y"], 0.005, 0.04),
    ]
    for c in comps:
        c.G_mount *= p["G_int_mult"]
    return CubeSatConfig(name=f"MinXSS-1 ({case}, β={beta:g}°)", size="3U", long_axis="Y",
                         panel_material="Al 6061-T6", panel_thickness=0.0025, panel_extra_areal_mass=1.0,
                         panel_extra_cp=900.0, eps_internal=0.04, G_edge=p["G_edge"], cell_efficiency=0.09,
                         faces=faces, components=comps, altitude_km=400.0, beta_deg=beta, attitude="sun",
                         env_case="nominal", solar_flux=1361.0, albedo=0.30, earth_ir=221.5,
                         n_orbits=8, dt=20.0)


@dataclass
class MinXSSResult:
    rows: list           # dict(case, item, model=(lo,hi), meas=(lo,hi), pred=(lo,hi), d_mid)
    results: dict        # case -> CubeSatResult


MODEL_NODE = {"ADCS": "ADCS", "CDH/EPS/MoBo": "CDH/EPS/MoBo", "Battery": "Battery",
              "X123 electronics": "X123 electronics", "Solar panel": "+Z"}


ARRAY = "Body solar array"


def simulate_minxss_case(case: str, params: dict | None = None, array_node: bool = False,
                         n_orbits: int = 8, dt: float = 20.0):
    """Run one MinXSS case.  array_node=True models the +X body solar array as its own node, joined to the
    +X plate by the Delrin-washer conductance 0.2 W/K (Table 7) and covering 60 % of that plate."""
    from .cubesat import CubeSatResult, build_cubesat_network, simulate_cubesat
    from .environment import PeriodicTable
    from .materials import COATINGS
    from .viewfactors import FACE_NAMES
    cfg = minxss_config(case, params, array_node)
    cfg.n_orbits, cfg.dt = n_orbits, dt
    if not array_node:
        return simulate_cubesat(cfg)
    net, orbit, fluxes, absorbed, elec, props = build_cubesat_network(cfg)
    k = FACE_NAMES.index("+Z")
    A, eps_p = props["area"][k], props["eps"][k]
    Aa = 0.6 * A
    cell = COATINGS["GaAs solar cell (w/ coverglass)"]
    net.add_radiation("+Z", "SPACE", -0.6 * eps_p * A)                  # plate area hidden behind the array
    net.add_node(ARRAY, 0.15 * 900.0, 293.15)
    net.add_radiation(ARRAY, "SPACE", cell.eps * Aa)
    net.add_conductor(ARRAY, "+Z", 0.2)
    net.add_radiation(ARRAY, "+Z", Aa / (1 / 0.8 + 1 / eps_p - 1))      # array back (FR4) <-> plate
    face = absorbed.copy()
    face[:, k] *= 0.4
    arr = Aa * (cell.alpha * (fluxes["solar"][:, k] + fluxes["albedo"][:, k]) + cell.eps * fluxes["ir"][:, k]) \
        - cfg.cell_efficiency * Aa * fluxes["solar"][:, k]
    table = PeriodicTable(fluxes["t"], np.column_stack([face, arr]), orbit.period)
    net.load_functions = []
    net.finalize()
    idx = np.array([net.idx(f) for f in FACE_NAMES] + [net.idx(ARRAY)])
    N = net.N

    def load(t, T):
        q = np.zeros(N)
        q[idx] = table(t)
        return q

    net.add_load_function(load)
    Qavg = net.Qconst.copy()
    Qavg[idx] += table.mean()
    T_ss = net.steady_state(loads=Qavg, run_hooks=False)
    P = orbit.period
    nsteps = int(np.ceil(n_orbits * P / dt))
    tr = net.transient(n_orbits * P, n_orbits * P / nsteps, T_init=T_ss, method="bdf2")
    return CubeSatResult(cfg, net, tr, fluxes, absorbed, elec, orbit, props, T_ss)


def _compare(case, r, array_node=False):
    lo = r.last_orbit()
    rows = []
    for item, d in FIG18[case].items():
        node = ARRAY if (array_node and item == "Solar panel") else MODEL_NODE[item]
        T = lo.T_C(node)
        m = (float(T.min()), float(T.max()))
        meas_mid = 0.5 * (d["meas"][0] + d["meas"][1])
        pred_mid = 0.5 * (d["pred"][0] + d["pred"][1])
        rows.append(dict(case=case, item=item, model=m, meas=d["meas"], pred=d["pred"],
                         d_mid=0.5 * (m[0] + m[1]) - meas_mid, d_mid_paper=pred_mid - meas_mid))
    return rows


def simulate_minxss() -> MinXSSResult:
    """V20: the untuned model exactly as first set up (one node per face)."""
    rows, res = [], {}
    for case in ("cold", "hot"):
        res[case] = simulate_minxss_case(case)
        rows += _compare(case, res[case])
    return MinXSSResult(rows, res)


def calibrate_minxss(max_iter: int = 30, n_orbits: int = 5, dt: float = 30.0):
    """Tune rail fraction, panel-edge conductance and internal-mount multiplier on the COLD case only
    (RMS of the 10 min/max endpoints); the hot case is kept out as an independent check."""
    from .correlation import nelder_mead
    keys = list(CAL_BOUNDS)
    cache = {}

    def obj(x):
        key = tuple(np.round(x, 5))
        if key not in cache:
            p = dict(zip(keys, map(float, x)))
            rows = _compare("cold", simulate_minxss_case("cold", p, True, n_orbits, dt), True)
            e = [m - t for row in rows for m, t in zip(row["model"], row["meas"])]
            cache[key] = float(np.sqrt(np.mean(np.square(e))))
        return cache[key]

    x, f, _ = nelder_mead(obj, [0.1, 1.0, 1.0], [0.08, 0.6, 0.6], max_iter=max_iter,
                          bounds=[CAL_BOUNDS[k] for k in keys])
    return dict(zip(keys, map(float, x))), f, len(cache)


@dataclass
class MinXSSCalResult:
    params: dict
    fit_rms: float          # cold-case endpoint RMS after calibration (training)
    evaluations: int
    rows: list              # cold (training) + hot (independent check) comparisons
    results: dict


def simulate_minxss_calibrated(max_iter: int = 30) -> MinXSSCalResult:
    params, f, n = calibrate_minxss(max_iter=max_iter)
    rows, res = [], {}
    for case in ("cold", "hot"):
        res[case] = simulate_minxss_case(case, params, True)
        rows += _compare(case, res[case], True)
    return MinXSSCalResult(params, f, n, rows, res)


def fig_minxss(r, fig=None, model_label="本程式（未調參）", title="MinXSS-1 在軌溫度範圍：量測 vs 本程式 vs 原論文模型"):
    from . import plotting as P
    fig = fig or P.new_figure(10, 4.8)
    axes = fig.subplots(1, 2, sharey=True)
    items = list(FIG18["cold"])
    for ax, case in zip(axes, ("cold", "hot")):
        rows = [x for x in r.rows if x["case"] == case]
        spec = [("meas", 0.24, "#2ca02c", 1.0, "在軌量測"), ("model", 0.0, "#1f77b4", 1.0, model_label),
                ("pred", -0.24, "#9467bd", 0.6, "論文 TD 模型（熱平衡調參）")]
        for k, x in enumerate(rows):
            y = len(items) - 1 - k
            for key, dy, col, al, lab in spec:
                lo, hi = x[key]
                w = max(hi - lo, 1.2)                       # keep near-constant ranges visible
                ax.barh(y + dy, w, left=0.5 * (lo + hi) - 0.5 * w, height=0.2, color=col, alpha=al,
                        label=lab if (k == 0 and ax is axes[0]) else None)
        ax.set_yticks(range(len(items)), items[::-1])
        ax.margins(x=0.05)
        ax.set_xlabel("溫度 [°C]")
        ax.set_title(f"{'冷' if case == 'cold' else '熱'}工況（β ≈ {CASE_BETA[case]:g}°）")
    fig.legend(loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=11)
    return fig
