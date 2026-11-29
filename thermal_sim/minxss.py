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


def minxss_config(case: str):
    from .cubesat import ComponentSpec, CubeSatConfig, FaceSpec
    from .orbit import eclipse_fraction
    from .constants import R_EARTH
    beta = CASE_BETA[case]
    sun_frac = 1.0 - eclipse_fraction(400e3, np.radians(beta), R_EARTH)
    ag = "Silver Teflon (MinXSS tuned)"
    faces = {"+Z": FaceSpec(ag, 0.6),                                        # MinXSS +X, body solar array
             "-Z": FaceSpec("MinXSS -X (half Ag-Teflon, half bare Al)", 0.0),
             "+X": FaceSpec(ag, 0.0), "-X": FaceSpec(ag, 0.0),                # MinXSS +/-Y radiators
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
    return CubeSatConfig(name=f"MinXSS-1 ({case}, β={beta:g}°)", size="3U", long_axis="Y",
                         panel_material="Al 6061-T6", panel_thickness=0.0025, panel_extra_areal_mass=1.0,
                         panel_extra_cp=900.0, eps_internal=0.04, G_edge=1.0, cell_efficiency=0.09,
                         faces=faces, components=comps, altitude_km=400.0, beta_deg=beta, attitude="sun",
                         env_case="nominal", solar_flux=1361.0, albedo=0.30, earth_ir=221.5,
                         n_orbits=8, dt=20.0)


@dataclass
class MinXSSResult:
    rows: list           # dict(case, item, model=(lo,hi), meas=(lo,hi), pred=(lo,hi), d_mid)
    results: dict        # case -> CubeSatResult


MODEL_NODE = {"ADCS": "ADCS", "CDH/EPS/MoBo": "CDH/EPS/MoBo", "Battery": "Battery",
              "X123 electronics": "X123 electronics", "Solar panel": "+Z"}


def simulate_minxss() -> MinXSSResult:
    from .cubesat import simulate_cubesat
    rows, res = [], {}
    for case in ("cold", "hot"):
        r = simulate_cubesat(minxss_config(case))
        res[case] = r
        lo = r.last_orbit()
        for item, d in FIG18[case].items():
            T = lo.T_C(MODEL_NODE[item])
            m = (float(T.min()), float(T.max()))
            mid = 0.5 * (m[0] + m[1])
            meas_mid = 0.5 * (d["meas"][0] + d["meas"][1])
            pred_mid = 0.5 * (d["pred"][0] + d["pred"][1])
            rows.append(dict(case=case, item=item, model=m, meas=d["meas"], pred=d["pred"],
                             d_mid=mid - meas_mid, d_mid_paper=pred_mid - meas_mid))
    return MinXSSResult(rows, res)


def fig_minxss(r: MinXSSResult, fig=None):
    from . import plotting as P
    fig = fig or P.new_figure(10, 4.8)
    axes = fig.subplots(1, 2, sharey=True)
    items = list(FIG18["cold"])
    for ax, case in zip(axes, ("cold", "hot")):
        rows = [x for x in r.rows if x["case"] == case]
        spec = [("meas", 0.24, "#2ca02c", 1.0, "在軌量測"), ("model", 0.0, "#1f77b4", 1.0, "本程式（未調參）"),
                ("pred", -0.24, "#9467bd", 0.6, "論文 TD 模型（熱平衡調參）")]
        for k, x in enumerate(rows):
            y = len(items) - 1 - k
            for key, dy, col, al, lab in spec:
                lo, hi = x[key]
                w = max(hi - lo, 1.2)                       # keep near-constant ranges visible
                ax.barh(y + dy, w, left=0.5 * (lo + hi) - 0.5 * w, height=0.2, color=col, alpha=al,
                        label=lab if (k == 0 and ax is axes[0]) else None)
        ax.set_yticks(range(len(items)), items[::-1])
        ax.set_xlabel("溫度 [°C]")
        ax.set_title(f"{'冷' if case == 'cold' else '熱'}工況（β ≈ {CASE_BETA[case]:g}°）")
    fig.legend(loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("MinXSS-1 在軌溫度範圍：量測 vs 本程式 vs 原論文模型", fontsize=11)
    return fig
