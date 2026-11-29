"""Verification & validation (V&V) suite.

Categories
  A  Code verification against exact analytic solutions (solver correctness, convergence order)
  B  Benchmarks against published standards / reference data (USSA-1976, Howell catalogue, ...)
  C  Cross-checks against independent methods or established empirical correlations
  D  Model-level conservation / consistency checks
Each case returns a CaseResult with quantitative metrics, tolerance, verdict and a figure.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np

from . import plotting as P
from .constants import SIGMA, KELVIN, SOLAR_CONSTANT, R_EARTH, MU_EARTH, G0
from .network import ThermalNetwork


@dataclass
class Metric:
    name: str
    value: float
    tol: float
    unit: str = ""
    mode: str = "abs_le"        # 'abs_le' : |value| <= tol ; 'range' : tol=(lo,hi)

    @property
    def passed(self) -> bool:
        if self.mode == "range":
            lo, hi = self.tol
            return lo <= self.value <= hi
        return abs(self.value) <= self.tol

    def tol_text(self):
        if self.mode == "range":
            return f"{self.tol[0]:g} … {self.tol[1]:g} {self.unit}"
        return f"≤ {self.tol:g} {self.unit}"


@dataclass
class CaseResult:
    cid: str
    title: str
    category: str
    reference: str
    description: str
    metrics: List[Metric]
    fig: object = None
    table: list = field(default_factory=list)
    runtime: float = 0.0

    @property
    def passed(self) -> bool:
        return all(m.passed for m in self.metrics)


CASES: List[Callable[[], CaseResult]] = []


def case(fn):
    CASES.append(fn)
    return fn


# =============================================================================== A: analytic
@case
def v01_lumped_convection():
    C, G, T0, Tinf = 1000.0, 2.0, 373.15, 293.15
    tau = C / G
    exact = lambda t: Tinf + (T0 - Tinf) * np.exp(-t / tau)

    def run(dt, method):
        n = ThermalNetwork("v01")
        n.add_node("body", C, T0)
        n.add_boundary("amb", Tinf)
        n.add_conductor("body", "amb", G)
        r = n.transient(2000.0, dt, method=method)
        return r.t, r.T_K("body")

    dts = np.array([200.0, 100.0, 50.0, 25.0, 12.5])
    errs = {}
    for m in ("euler", "bdf2"):
        errs[m] = np.array([np.max(np.abs(T - exact(t))) for t, T in (run(d, m) for d in dts)])
    order = {m: np.polyfit(np.log(dts[1:]), np.log(errs[m][1:]), 1)[0] for m in errs}
    fig = P.new_figure(10, 4)
    a1, a2 = fig.subplots(1, 2)
    t, T = run(50.0, "bdf2")
    tf = np.linspace(0, 2000, 400)
    a1.plot(tf, exact(tf) - KELVIN, "k-", lw=2, label="解析解 exact")
    a1.plot(t, T - KELVIN, "o", color=P.PALETTE[1], ms=4, label="BDF2, Δt=50 s")
    t, T = run(200.0, "euler")
    a1.plot(t, T - KELVIN, "s", color=P.PALETTE[0], ms=4, label="Euler, Δt=200 s")
    a1.set_xlabel("t [s]"); a1.set_ylabel("T [°C]"); a1.legend(); a1.set_title("集總熱容冷卻 T(t)")
    for m, c in (("euler", P.PALETTE[0]), ("bdf2", P.PALETTE[1])):
        a2.loglog(dts, errs[m], "o-", color=c, label=f"{m}: 階數 p={order[m]:.2f}")
    a2.loglog(dts, errs["euler"][0] * (dts / dts[0]), "k:", lw=0.8, label="斜率 1")
    a2.loglog(dts, errs["bdf2"][0] * (dts / dts[0]) ** 2, "k--", lw=0.8, label="斜率 2")
    a2.set_xlabel("Δt [s]"); a2.set_ylabel("最大誤差 [K]"); a2.legend(fontsize=8); a2.set_title("時間收斂階數")
    return CaseResult(
        "V01", "集總熱容對流冷卻（指數解）與時間收斂階數", "A 解析解",
        "Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, §5.2 (lumped capacitance)",
        "單節點 C=1000 J/K 經 G=2 W/K 冷卻至 20 °C，比較 T(t)=T∞+(T0−T∞)e^(−t/τ)。並以 5 種時間步長量測收斂階數："
        "後退歐拉應為 1 階、BDF2 應為 2 階。",
        [Metric("BDF2 最大誤差 (Δt=12.5 s)", errs["bdf2"][-1], 0.01, "K"),
         Metric("Euler 收斂階數", order["euler"], (0.9, 1.1), "", "range"),
         Metric("BDF2 收斂階數", order["bdf2"], (1.85, 2.15), "", "range")], fig)


@case
def v02_radiative_cooling():
    C, eA, T0 = 900.0, 0.01, 400.0
    exact = lambda t: (T0 ** -3 + 3 * SIGMA * eA * t / C) ** (-1 / 3)
    n = ThermalNetwork("v02")
    n.add_node("plate", C, T0)
    n.add_boundary("space", 0.0)
    n.add_radiation("plate", "space", eA)
    r = n.transient(40000.0, 20.0)
    err = np.max(np.abs(r.T_K("plate") - exact(r.t)))
    fig = P.new_figure(8, 4)
    ax = fig.add_subplot(111)
    ax.plot(r.t / 3600, exact(r.t), "k-", lw=2, label="解析解")
    ax.plot(r.t[::50] / 3600, r.T_K("plate")[::50], "o", color=P.PALETTE[1], label="數值 BDF2 Δt=20 s")
    ax.set_xlabel("t [h]"); ax.set_ylabel("T [K]"); ax.legend(); ax.set_title("純輻射冷卻至 0 K")
    return CaseResult(
        "V02", "純輻射冷卻至深太空（非線性 T⁴ 解析解）", "A 解析解",
        "C dT/dt = −σεA T⁴ ⇒ T(t) = (T0⁻³ + 3σεA t / C)^(−1/3)",
        "驗證非線性輻射項與 Newton-Raphson 隱式求解。C=900 J/K、εA=0.01 m²、T0=400 K。",
        [Metric("最大誤差", err, 0.05, "K")], fig)


@case
def v03_radiative_equilibrium():
    S = SOLAR_CONSTANT
    out = []
    # (a) sun-facing plate, insulated back
    a, e = 0.91, 0.85
    n = ThermalNetwork("v03a")
    n.add_node("plate", 1.0, 300.0, Q=a * S * 1.0)
    n.add_boundary("space", 0.0)
    n.add_radiation("plate", "space", e * 1.0)
    Tp = n.steady_state()[0]
    Tp_ex = (a * S / (e * SIGMA)) ** 0.25
    # (b) isothermal black sphere at 1 AU
    r = 0.5
    n = ThermalNetwork("v03b")
    n.add_node("sphere", 1.0, 300.0, Q=S * math.pi * r * r)
    n.add_boundary("space", 0.0)
    n.add_radiation("sphere", "space", 4 * math.pi * r * r)
    Ts = n.steady_state()[0]
    Ts_ex = (S / (4 * SIGMA)) ** 0.25
    fig = P.new_figure(8, 3.5)
    ax = fig.add_subplot(111)
    ax.bar([0, 1], [Tp_ex, Ts_ex], width=0.35, color="0.6", label="解析解")
    ax.bar([0.38, 1.38], [Tp, Ts], width=0.35, color=P.PALETTE[0], label="穩態求解器")
    ax.set_xticks([0.19, 1.19], [f"向日平板 α/ε={a}/{e}", "黑體球 1 AU"])
    ax.set_ylabel("T [K]"); ax.legend(); ax.set_ylim(0, 450)
    for x, v in ((0.38, Tp), (1.38, Ts)):
        ax.text(x, v + 5, f"{v:.2f} K", ha="center")
    ax.set_title("輻射平衡溫度")
    return CaseResult(
        "V03", "輻射平衡溫度（向日平板、1 AU 黑體球）", "A 解析解",
        "T = (αS/(εσ))^¼；黑體球 T = (S/4σ)^¼ ≈ 278 K（S=1361 W/m²，教科書經典值）",
        "以穩態 Newton 求解器計算，驗證輻射邊界與熱負載組裝。",
        [Metric("平板誤差", Tp - Tp_ex, 1e-6, "K"), Metric("球體誤差", Ts - Ts_ex, 1e-6, "K"),
         Metric("黑體球溫度", Ts, (277.5, 279.5), "K", "range")], fig)


@case
def v04_two_node():
    C = np.array([500.0, 2000.0]); G12, G2b, Tb = 1.5, 0.8, 280.0
    T0 = np.array([350.0, 300.0])
    A = np.array([[-G12 / C[0], G12 / C[0]], [G12 / C[1], -(G12 + G2b) / C[1]]])
    b = np.array([0.0, G2b * Tb / C[1]])
    Tss = np.linalg.solve(A, -b)
    lam, V = np.linalg.eig(A)
    c0 = np.linalg.solve(V, T0 - Tss)
    exact = lambda t: Tss[None, :] + (V @ (c0[:, None] * np.exp(lam[:, None] * t[None, :]))).T.real
    n = ThermalNetwork("v04")
    n.add_node("n1", C[0], T0[0]); n.add_node("n2", C[1], T0[1]); n.add_boundary("b", Tb)
    n.add_conductor("n1", "n2", G12); n.add_conductor("n2", "b", G2b)
    r = n.transient(8000.0, 5.0)
    Te = exact(r.t)
    err = np.max(np.abs(r.T[:, :2] - Te))
    fig = P.new_figure(8, 4)
    ax = fig.add_subplot(111)
    for k in range(2):
        ax.plot(r.t, Te[:, k] - KELVIN, "k-", lw=2)
        ax.plot(r.t[::40], r.T[::40, k] - KELVIN, "o", color=P.PALETTE[k], label=f"節點 {k + 1} 數值")
    ax.set_xlabel("t [s]"); ax.set_ylabel("T [°C]"); ax.legend(); ax.set_title("雙節點網路（黑線=特徵值解析解）")
    return CaseResult(
        "V04", "雙節點耦合網路（特徵值解析解）", "A 解析解",
        "線性 ODE 系統 dT/dt = A T + b 之矩陣指數解",
        "驗證多節點耦合、邊界節點及矩陣組裝。", [Metric("最大誤差", err, 0.01, "K")], fig)


@case
def v05_semi_infinite_flux():
    from .materials import MATERIALS
    from .wall import Layer, add_wall
    m = MATERIALS["Stainless 304"]
    alpha = m.diffusivity
    q0, t_end, Ti = 5.0e4, 40.0, 300.0
    n = ThermalNetwork("v05")
    out, inn, cells, xs = add_wall(n, "w", [Layer("Stainless 304", 0.08, 160)], 1.0, Ti)
    n.add_load(out, q0)
    r = n.transient(t_end, 0.02)
    ts = r.t[1:]
    Ts_ex = Ti + 2 * q0 / m.k * np.sqrt(alpha * ts / math.pi)
    Ts_num = r.T_K(out)[1:]
    rel = np.max(np.abs(Ts_num - Ts_ex)[ts > 2.0] / (Ts_ex - Ti)[ts > 2.0])
    from math import erfc
    prof_ex = np.array([Ti + 2 * q0 / m.k * math.sqrt(alpha * t_end / math.pi) * math.exp(-x * x / (4 * alpha * t_end))
                        - q0 * x / m.k * erfc(x / (2 * math.sqrt(alpha * t_end))) for x in xs])
    prof_num = np.array([r.T_K(c)[-1] for c in cells])
    perr = np.max(np.abs(prof_num - prof_ex))
    fig = P.new_figure(10, 4)
    a1, a2 = fig.subplots(1, 2)
    a1.plot(ts, Ts_ex - Ti, "k-", lw=2, label="解析 2q√(αt/π)/k")
    a1.plot(ts[::100], Ts_num[::100] - Ti, "o", color=P.PALETTE[1], label="數值（表面節點）")
    a1.set_xlabel("t [s]"); a1.set_ylabel("表面溫升 [K]"); a1.legend(); a1.set_title("表面溫度")
    a2.plot(xs * 1e3, prof_ex - Ti, "k-", lw=2, label="解析 erfc 解")
    a2.plot(xs[::4] * 1e3, prof_num[::4] - Ti, "o", ms=4, color=P.PALETTE[0], label="數值")
    a2.set_xlim(0, 40); a2.set_xlabel("深度 x [mm]"); a2.set_ylabel("溫升 [K]"); a2.legend(); a2.set_title(f"t={t_end:.0f} s 溫度剖面")
    return CaseResult(
        "V05", "半無限固體定熱通量加熱（壁面 1-D 傳導）", "A 解析解",
        "Carslaw & Jaeger, Conduction of Heat in Solids (1959) §2.9；Incropera Eq. 5.59",
        "不鏽鋼壁 q=50 kW/m²，驗證火箭壁面有限體積離散與表面算術節點。",
        [Metric("表面溫升相對誤差 (t>2 s)", rel, 0.01, ""), Metric("剖面最大誤差", perr, 0.3, "K")], fig)


@case
def v06_composite_wall():
    from .materials import MATERIALS
    from .wall import Layer, add_wall
    Th, Tc, ho, hi = 400.0, 300.0, 50.0, 10.0
    L = [Layer("Al 6061-T6", 0.005, 5), Layer("GFRP / fiberglass", 0.003, 6)]
    n = ThermalNetwork("v06")
    out, inn, cells, xs = add_wall(n, "w", L, 1.0, 320.0)
    n.add_boundary("hot", Th); n.add_boundary("cold", Tc)
    n.add_conductor(out, "hot", ho); n.add_conductor(inn, "cold", hi)
    T = n.steady_state()
    Rtot = 1 / ho + sum(l.thickness / MATERIALS[l.material].k for l in L) + 1 / hi
    q_ex = (Th - Tc) / Rtot
    q_num = ho * (Th - T[n.idx(out)])
    T_if_ex = Th - q_ex * (1 / ho + L[0].thickness / MATERIALS[L[0].material].k)
    # interface temperature from the two cells adjacent to the interface (linear in each layer)
    fig = P.new_figure(7, 3.5)
    ax = fig.add_subplot(111)
    xs_all = np.r_[0, xs, sum(l.thickness for l in L)] * 1e3
    T_all = np.r_[T[n.idx(out)], [T[n.idx(c)] for c in cells], T[n.idx(inn)]]
    x_ex = np.array([0, L[0].thickness, L[0].thickness + L[1].thickness]) * 1e3
    T_ex = np.array([Th - q_ex / ho, T_if_ex, Tc + q_ex / hi])
    ax.plot(x_ex, T_ex - KELVIN, "k-", lw=2, label="解析（串聯熱阻）")
    ax.plot(xs_all, T_all - KELVIN, "o", color=P.PALETTE[1], label="數值節點")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("T [°C]"); ax.legend(); ax.set_title(f"複合壁穩態：q={q_num:.2f} W/m²")
    return CaseResult(
        "V06", "雙層複合壁穩態熱傳（串聯熱阻）", "A 解析解",
        "q = ΔT / (1/h_o + Σ L/k + 1/h_i)", "鋁 5 mm + 玻纖 3 mm，兩側對流邊界。",
        [Metric("熱通量相對誤差", (q_num - q_ex) / q_ex, 1e-9, "")], fig)


@case
def v07_ramp_boundary():
    C, G, T0, rate = 2000.0, 4.0, 280.0, 0.01
    tau = C / G
    n = ThermalNetwork("v07")
    n.add_node("body", C, T0)
    n.add_boundary("env", lambda t: T0 + rate * t)
    n.add_conductor("body", "env", G)
    r = n.transient(6000.0, 10.0)
    ex = T0 + rate * r.t - rate * tau * (1 - np.exp(-r.t / tau))
    err = np.max(np.abs(r.T_K("body") - ex))
    fig = P.new_figure(8, 4)
    ax = fig.add_subplot(111)
    ax.plot(r.t, T0 + rate * r.t - KELVIN, ":", color="0.4", label="邊界溫度（線性上升）")
    ax.plot(r.t, ex - KELVIN, "k-", lw=2, label="解析解")
    ax.plot(r.t[::30], r.T_K("body")[::30] - KELVIN, "o", color=P.PALETTE[1], label="數值")
    ax.set_xlabel("t [s]"); ax.set_ylabel("T [°C]"); ax.legend(); ax.set_title("時變邊界溫度響應")
    return CaseResult(
        "V07", "時變邊界溫度（線性升溫）之響應", "A 解析解",
        "T(t) = T0 + r t − r τ (1 − e^(−t/τ))", "驗證時變邊界節點（火箭恢復溫度、試驗腔壁溫度）處理。",
        [Metric("最大誤差", err, 0.01, "K")], fig)


@case
def v08_grey_enclosure():
    from .viewfactors import grey_enclosure_exchange
    T1, T2 = 400.0, 300.0
    rows = []
    errs = []
    # concentric spheres
    for r1, r2, e1, e2 in ((0.1, 0.3, 0.3, 0.6), (0.2, 0.25, 0.05, 0.9), (0.1, 1.0, 0.8, 0.1)):
        A1, A2 = 4 * math.pi * r1 ** 2, 4 * math.pi * r2 ** 2
        F = np.array([[0, 1], [A1 / A2, 1 - A1 / A2]])
        Rx = grey_enclosure_exchange([A1, A2], [e1, e2], F)
        q_num = SIGMA * Rx[0, 1] * (T1 ** 4 - T2 ** 4)
        q_ex = SIGMA * A1 * (T1 ** 4 - T2 ** 4) / (1 / e1 + A1 / A2 * (1 / e2 - 1))
        errs.append((q_num - q_ex) / q_ex)
        rows.append(("同心球", f"r1={r1}, r2={r2}, ε=({e1},{e2})", q_ex, q_num))
    # infinite parallel plates (F12 = 1)
    for e1, e2 in ((0.05, 0.05), (0.8, 0.3)):
        Rx = grey_enclosure_exchange([1.0, 1.0], [e1, e2], np.array([[0, 1.0], [1.0, 0]]))
        q_num = SIGMA * Rx[0, 1] * (T1 ** 4 - T2 ** 4)
        q_ex = SIGMA * (T1 ** 4 - T2 ** 4) / (1 / e1 + 1 / e2 - 1)
        errs.append((q_num - q_ex) / q_ex)
        rows.append(("無限平行板", f"ε=({e1},{e2})", q_ex, q_num))
    fig = P.new_figure(8, 3.5)
    ax = fig.add_subplot(111)
    ax.bar(np.arange(len(rows)) - 0.18, [r[2] for r in rows], 0.36, color="0.6", label="解析")
    ax.bar(np.arange(len(rows)) + 0.18, [r[3] for r in rows], 0.36, color=P.PALETTE[0], label="輻射度法")
    ax.set_xticks(range(len(rows)), [f"{r[0]}\n{r[1]}" for r in rows], fontsize=7)
    ax.set_ylabel("淨輻射熱流 [W]"); ax.set_yscale("log"); ax.legend(); ax.set_title("灰體封閉空間交換")
    return CaseResult(
        "V08", "灰體封閉空間輻射交換（輻射度法）", "A 解析解",
        "Incropera Table 13.3：同心球、無限平行板兩表面封閉空間",
        "驗證立方衛星內部輻射（radiosity / script-F）計算。", [Metric("最大相對誤差", float(np.max(np.abs(errs))), 1e-10, "")],
        fig, table=rows)


# =============================================================================== B: benchmarks
@case
def v09_box_view_factors():
    from .viewfactors import box_view_factors, box_face_dims, monte_carlo_rect_vf
    F1 = box_view_factors((1, 1, 1))
    ref_opp, ref_adj = 0.19982, 0.20004
    L = (0.1, 0.1, 0.3405)   # 3U interior
    F = box_view_factors(L)
    A = box_face_dims(L)
    Lx, Ly, Lz = L
    n_mc = 600_000
    # +X face (x=Lx) looking in -x ; u1 x v1 must be -x
    mc = {
        "+X→-X": monte_carlo_rect_vf((Lx, 0, 0), (0, 0, Lz), (0, Ly, 0), (0, 0, 0), (0, Ly, 0), (0, 0, Lz), n_mc, 1),
        "+X→+Y": monte_carlo_rect_vf((Lx, 0, 0), (0, 0, Lz), (0, Ly, 0), (0, Ly, 0), (Lx, 0, 0), (0, 0, Lz), n_mc, 2),
        "+X→+Z": monte_carlo_rect_vf((Lx, 0, 0), (0, 0, Lz), (0, Ly, 0), (0, 0, Lz), (Lx, 0, 0), (0, Ly, 0), n_mc, 3),
        "+Z→-Z": monte_carlo_rect_vf((0, 0, Lz), (0, Ly, 0), (Lx, 0, 0), (0, 0, 0), (Lx, 0, 0), (0, Ly, 0), n_mc, 4),
    }
    an = {"+X→-X": F[0, 1], "+X→+Y": F[0, 2], "+X→+Z": F[0, 4], "+Z→-Z": F[4, 5]}
    zs = {k: (an[k] - mc[k]) / math.sqrt(max(mc[k] * (1 - mc[k]), 1e-12) / n_mc) for k in mc}
    fig = P.new_figure(8, 3.8)
    ax = fig.add_subplot(111)
    keys = list(mc)
    ax.bar(np.arange(4) - 0.18, [an[k] for k in keys], 0.36, color=P.PALETTE[0], label="Howell 閉合解")
    ax.bar(np.arange(4) + 0.18, [mc[k] for k in keys], 0.36, color=P.PALETTE[3], label=f"蒙地卡羅 N={n_mc:,}")
    ax.set_xticks(range(4), keys)
    ax.set_ylabel("視角因子 F"); ax.legend(); ax.set_title("3U 內部空腔視角因子：閉合解 vs. 蒙地卡羅射線追蹤")
    table = [(k, an[k], mc[k], zs[k]) for k in keys]
    return CaseResult(
        "V09", "矩形箱體內部視角因子（Howell 型錄 C-11/C-14）", "B 文獻基準",
        "J. R. Howell, A Catalog of Radiation Heat Transfer Configuration Factors：立方體對面 0.1998、鄰面 0.2000",
        "立方體與 3U 空腔：閉合解 vs. 參考值、獨立蒙地卡羅射線追蹤（|z|<4 表示統計一致），並檢查總和律與互易律。",
        [Metric("立方體對面 F 與型錄差", F1[0, 1] - ref_opp, 1e-4), Metric("立方體鄰面 F 與型錄差", F1[0, 2] - ref_adj, 1e-4),
         Metric("總和律 |ΣF−1|", float(np.max(np.abs(F.sum(1) - 1))), 1e-12),
         Metric("互易律 |A_iF_ij−A_jF_ji|", float(np.max(np.abs(A[:, None] * F - (A[:, None] * F).T))), 1e-14, "m²"),
         Metric("蒙地卡羅最大 |z|", float(max(abs(v) for v in zs.values())), 4.0, "σ")], fig, table)


@case
def v10_plate_earth_vf():
    from .environment import EarthCapIntegrator
    from .viewfactors import plate_earth_vf, sphere_earth_vf
    fig = P.new_figure(9, 4.2)
    ax = fig.add_subplot(111)
    th = np.radians(np.arange(0, 181, 5.0))
    worst = 0.0
    worst_s = 0.0
    for k, h in enumerate((300e3, 500e3, 800e3, 2000e3, 35786e3)):
        I = EarthCapIntegrator(h)
        n = np.stack([np.sin(th), 0 * th, -np.cos(th)], 1)
        fnum, _ = I.factors(n, np.array([0, 0, 1.0]))
        fan = plate_earth_vf(th, I.H)
        worst = max(worst, float(np.max(np.abs(fnum - fan))))
        worst_s = max(worst_s, abs(I.sphere_factors(np.array([0, 0, 1.0]))[0] - float(sphere_earth_vf(I.H))))
        ax.plot(np.degrees(th), fan, "-", color=P.PALETTE[k], label=f"h={h / 1e3:.0f} km 閉合解")
        ax.plot(np.degrees(th[::3]), fnum[::3], "o", ms=3.5, color=P.PALETTE[k])
    ax.set_xlabel("面板法向與天底夾角 θ [°]"); ax.set_ylabel("F 平板→地球")
    ax.set_title("平板對地球視角因子：閉合解（線）vs. 地球球冠數值積分（點）"); ax.legend(fontsize=8)
    return CaseResult(
        "V10", "平板對地球視角因子（地球紅外/反照）", "B 文獻基準",
        "Gilmore, Spacecraft Thermal Control Handbook Vol. I (2002) ch.2；NASA TFAWS 軌道熱環境講義之平板-球體視角因子閉合式",
        "以獨立之球冠 Gauss-Legendre 數值積分驗證閉合式（含部分可見區），涵蓋 300 km 至 GEO。",
        [Metric("平板 F 最大絕對差", worst, 5e-4), Metric("球體（翻滾平均）F 差", worst_s, 1e-6)], fig)


@case
def v11_eclipse():
    from .orbit import CircularOrbit, eclipse_fraction
    h = 420e3
    betas = np.radians(np.arange(0, 80.1, 2.0))
    an = np.array([eclipse_fraction(h, b) for b in betas])
    num = []
    for b in betas:
        o = CircularOrbit(h, b)
        th = np.linspace(0, 2 * np.pi, 200000, endpoint=False)
        num.append(o.in_eclipse(th).mean())
    num = np.array(num)
    o0 = CircularOrbit(h, 0.0)
    t_ecl = an[0] * o0.period / 60
    fig = P.new_figure(8, 4)
    ax = fig.add_subplot(111)
    ax.plot(np.degrees(betas), an * o0.period / 60, "k-", lw=2, label="解析式")
    ax.plot(np.degrees(betas), num * o0.period / 60, "o", ms=4, color=P.PALETTE[1], label="軌道取樣（圓柱陰影）")
    ax.axvline(np.degrees(o0.beta_critical), color="0.5", ls=":")
    ax.text(np.degrees(o0.beta_critical), 5, f" β*={np.degrees(o0.beta_critical):.1f}°", fontsize=8)
    ax.set_xlabel("β [°]"); ax.set_ylabel("地影時間 [min]")
    ax.set_title(f"h=420 km（類 ISS）：β=0 地影 {t_ecl:.1f} min / 週期 {o0.period / 60:.1f} min")
    ax.legend()
    return CaseResult(
        "V11", "軌道地影時間（類 ISS 軌道）", "B 文獻基準",
        "Rickman, NASA TFAWS 'Introduction to Orbital Mechanics and Spacecraft Attitudes for Thermal Engineers' 地影比例式；"
        "ISS 最長地影約 36 min（約 92–93 min 週期）",
        "比較地影比例解析式與幾何取樣，並與 ISS 公開之約 36 分鐘最長地影比對。",
        [Metric("解析 vs 取樣 最大差（軌道比例）", float(np.max(np.abs(an - num))), 2e-4),
         Metric("β=0 地影時間", t_ecl, (35.0, 37.0), "min", "range"),
         Metric("週期", o0.period / 60, (92.0, 93.5), "min", "range")], fig)


@case
def v12_ussa76():
    from .atmosphere import USSA76_TABLE, atmosphere
    rows = []
    worst = dict(T=0.0, p=0.0, rho=0.0)
    for z, T, p, rho in USSA76_TABLE:
        a = atmosphere(z)
        e = dict(T=a["T"] - T, p=a["p"] / p - 1, rho=a["rho"] / rho - 1)
        worst = {k: max(worst[k], abs(e[k])) for k in e}
        rows.append((z / 1e3, T, a["T"], p, a["p"], rho, a["rho"]))
    zz = np.linspace(0, 86e3, 300)
    A = [atmosphere(z) for z in zz]
    fig = P.new_figure(10, 4.2)
    a1, a2 = fig.subplots(1, 2, sharey=True)
    a1.plot([x["T"] for x in A], zz / 1e3, "k-")
    a1.plot([r[1] for r in rows], [r[0] for r in rows], "o", color=P.PALETTE[1], label="USSA-1976 表列")
    a1.set_xlabel("T [K]"); a1.set_ylabel("幾何高度 [km]"); a1.legend()
    a2.semilogx([x["rho"] for x in A], zz / 1e3, "k-", label="本程式")
    a2.semilogx([r[5] for r in rows], [r[0] for r in rows], "o", color=P.PALETTE[1], label="USSA-1976 表列")
    a2.set_xlabel("ρ [kg/m³]"); a2.legend()
    fig.suptitle("美國標準大氣 1976：模型 vs. 官方表列值")
    return CaseResult(
        "V12", "美國標準大氣 1976（火箭氣動加熱輸入）", "B 文獻基準",
        "U.S. Standard Atmosphere, 1976 (NOAA-S/T 76-1562, NASA-TM-X-74335) 官方表列值",
        "0–80 km 共 13 個高度之溫度、壓力、密度。",
        [Metric("溫度最大差", worst["T"], 0.01, "K"), Metric("壓力最大相對差", worst["p"], 1e-4, ""),
         Metric("密度最大相對差", worst["rho"], 1e-4, "")], fig, rows)


@case
def v13_rocket_ideal():
    from .trajectory import RocketConfig, simulate_trajectory, ideal_vertical_solution
    c = RocketConfig(dry_mass=30, propellant_mass=30, thrust=3500, burn_time=20, launch_elevation_deg=90,
                     rail_length=0.0, drag=False, inverse_square_gravity=False, dt=0.02)
    tj = simulate_trajectory(c)
    ex = ideal_vertical_solution(60.0, 30.0, 3500.0, 20.0)
    ib = np.searchsorted(tj.t, 20.0 - 1e-9)
    vb, hb = tj.V[ib], tj.z[ib]
    tt = np.linspace(0, 20, 200)
    mdot = 30 / 20
    vt = -ex["ve"] * np.log(1 - mdot * tt / 60) - G0 * tt
    fig = P.new_figure(8, 4)
    ax = fig.add_subplot(111)
    ax.plot(tj.t, tj.V, color=P.PALETTE[0], lw=2, label="數值 RK4")
    ax.plot(tt, vt, "k--", label="Tsiolkovsky − g t")
    ax.set_xlabel("t [s]"); ax.set_ylabel("V [m/s]"); ax.legend()
    ax.set_title(f"理想垂直飛行：遠地點 數值 {tj.apogee / 1e3:.3f} km / 解析 {ex['apogee'] / 1e3:.3f} km")
    return CaseResult(
        "V13", "火箭彈道（理想火箭方程式）", "A 解析解",
        "Tsiolkovsky：Δv = v_e ln(m0/mf)；定重力無阻力垂直飛行之熄火高度與遠地點閉合解",
        "驗證彈道積分器（推力、質量流率、重力）。",
        [Metric("熄火速度相對誤差", vb / ex["v_burnout"] - 1, 1e-4), Metric("熄火高度相對誤差", hb / ex["h_burnout"] - 1, 1e-4),
         Metric("遠地點相對誤差", tj.apogee / ex["apogee"] - 1, 1e-4)], fig)


# =============================================================================== C: cross-checks
@case
def v14_stagnation_heating():
    from .aeroheating import fay_riddell, sutton_graves, detra_kemp_riddell
    from .atmosphere import atmosphere
    ratios_sg, ratios_dkr = [], []
    for z in (30e3, 40e3, 50e3, 60e3, 70e3):
        for V in (2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0):
            for Rn in (0.05, 0.3, 1.0):
                rho = atmosphere(z)["rho"]
                q, T0, coef = fay_riddell(z, V, Rn, 300.0)
                ratios_sg.append(q / sutton_graves(rho, V, Rn))
                ratios_dkr.append(q / detra_kemp_riddell(rho, V, Rn))
    ratios_sg, ratios_dkr = np.array(ratios_sg), np.array(ratios_dkr)
    Vs = np.linspace(1000, 7500, 60)
    z, Rn = 50e3, 0.3
    rho = atmosphere(z)["rho"]
    fig = P.new_figure(10, 4)
    a1, a2 = fig.subplots(1, 2)
    a1.semilogy(Vs, [fay_riddell(z, v, Rn, 300.0)[0] / 1e4 for v in Vs], color=P.PALETTE[0], lw=2, label="Fay–Riddell（本程式）")
    a1.semilogy(Vs, [sutton_graves(rho, v, Rn) / 1e4 for v in Vs], "--", color=P.PALETTE[1], label="Sutton–Graves")
    a1.semilogy(Vs, [detra_kemp_riddell(rho, v, Rn) / 1e4 for v in Vs], ":", color=P.PALETTE[2], lw=2, label="Detra–Kemp–Riddell")
    a1.set_xlabel("V [m/s]"); a1.set_ylabel("駐點熱通量 [W/cm²]"); a1.legend(fontsize=8); a1.set_title("h=50 km, Rn=0.3 m")
    a2.hist(ratios_sg, bins=20, alpha=0.7, color=P.PALETTE[1], label="FR / SG")
    a2.hist(ratios_dkr, bins=20, alpha=0.7, color=P.PALETTE[2], label="FR / DKR")
    a2.set_xlabel("比值"); a2.set_ylabel("案例數"); a2.legend(); a2.set_title("90 組條件（30–70 km, 2–7 km/s, Rn 0.05–1 m）")
    return CaseResult(
        "V14", "駐點氣動加熱：Fay–Riddell vs. 兩種經驗關係式", "C 交叉比對",
        "Fay & Riddell, J. Aeronaut. Sci. 25 (1958)；Sutton & Graves, NASA TR R-376 (1971)；"
        "Detra, Kemp & Riddell, Jet Propulsion 27 (1957)（以震波管試驗數據擬合）",
        "在兩關係式適用之高超音速區域比較，三者應一致於工程精度（±20 %）。",
        [Metric("FR/SG 比值範圍下限", float(ratios_sg.min()), (0.8, 1.2), "", "range"),
         Metric("FR/SG 比值範圍上限", float(ratios_sg.max()), (0.8, 1.2), "", "range"),
         Metric("FR/DKR 比值範圍下限", float(ratios_dkr.min()), (0.8, 1.2), "", "range"),
         Metric("FR/DKR 比值範圍上限", float(ratios_dkr.max()), (0.8, 1.2), "", "range")], fig)


@case
def v15_taylor_maccoll():
    from .aeroheating import taylor_maccoll, wedge_shock_angle
    rows = []
    sim_err = []
    for M in (3.0, 4.0, 6.0, 8.0, 10.0, 15.0):
        for thd in (5.0, 10.0, 15.0, 20.0):
            th = math.radians(thd)
            s = taylor_maccoll(M, th)
            K = M * th
            if s is None:
                continue
            approx = th * math.sqrt((1.4 + 1) / 2 + 1 / K ** 2)
            if K >= 1.0:
                sim_err.append(s["beta"] / approx - 1)
            wb = wedge_shock_angle(M, th)
            rows.append((M, thd, math.degrees(s["beta"]), math.degrees(approx), math.degrees(wb) if wb else float("nan")))
    s0 = taylor_maccoll(3.0, math.radians(0.5))
    mach_lim = math.degrees(s0["beta"] - math.asin(1 / 3.0))
    weaker = all(r[2] < r[4] for r in rows if r[4] == r[4])
    fig = P.new_figure(8, 4)
    ax = fig.add_subplot(111)
    for k, thd in enumerate((5.0, 10.0, 15.0, 20.0)):
        rr = [r for r in rows if r[1] == thd]
        ax.plot([r[0] for r in rr], [r[2] for r in rr], "o-", color=P.PALETTE[k], label=f"θc={thd:.0f}° Taylor–Maccoll")
        ax.plot([r[0] for r in rr], [r[3] for r in rr], "--", color=P.PALETTE[k], lw=0.9)
        ax.plot([r[0] for r in rr], [r[4] for r in rr], ":", color=P.PALETTE[k], lw=0.9)
    ax.set_xlabel("M∞"); ax.set_ylabel("震波角 β [°]")
    ax.set_title("圓錐震波角：精確解（實線）、高超音速相似律（虛線）、楔形 2-D（點線）"); ax.legend(fontsize=8)
    return CaseResult(
        "V15", "圓錐超音速流場（Taylor–Maccoll）", "C 交叉比對",
        "Anderson, Modern Compressible Flow ch.10；高超音速相似律 β/θc ≈ √((γ+1)/2 + 1/K²)（K=M θc）",
        "檢查：θc→0 時 β→Mach 角；K≥1 時與相似律一致；圓錐震波必弱於同角度楔形震波。",
        [Metric("θc=0.5° 時 β−μ", mach_lim, 0.5, "°"),
         Metric("與相似律最大相對差 (K≥1)", float(np.max(np.abs(sim_err))), 0.05, ""),
         Metric("圓錐震波弱於楔形（1=是）", 1.0 if weaker else 0.0, (1, 1), "", "range")], fig, rows)


# =============================================================================== D: model-level
@case
def v16_cubesat_isothermal():
    from .cubesat import CubeSatConfig, ComponentSpec, FaceSpec, build_cubesat_network
    from .orbit import eclipse_fraction
    from .viewfactors import sphere_earth_vf, FACE_NAMES
    h = 500e3
    cfg = CubeSatConfig(name="isothermal check", attitude="tumble", altitude_km=h / 1e3, beta_deg=0.0, albedo=0.0,
                        G_edge=1e4, faces={f: FaceSpec("Black body (ideal)", 0.0) for f in FACE_NAMES},
                        components=[ComponentSpec("core", 1.0, 900.0, power=0.0, G_mount=1e4, area=0.02)],
                        flux_steps=7200, dt=10.0)
    net, orbit, fluxes, absorbed, elec, props = build_cubesat_network(cfg)
    Qavg = net.Qconst.copy()
    Qavg[net.meta["face_index"]] += net.meta["table"].mean()
    T = net.steady_state(loads=Qavg, run_hooks=False)
    fE = eclipse_fraction(h, 0.0)
    H = (R_EARTH + h) / R_EARTH
    env = cfg.environment()
    T_hand = ((env.solar_flux * (1 - fE) / 4 + env.earth_ir * float(sphere_earth_vf(H))) / SIGMA) ** 0.25
    Tn = T[net.idx("+X")]
    spread = float(np.ptp([T[net.idx(n)] for n in net.names if n != "SPACE"]))
    fig = P.new_figure(7, 3.5)
    ax = fig.add_subplot(111)
    ax.bar(["手算 (S(1−f_E)/4 + q_IR F̄)/σ", "多節點模型（軌道平均）"], [T_hand - KELVIN, Tn - KELVIN],
           color=["0.6", P.PALETTE[0]])
    for k, v in enumerate([T_hand, Tn]):
        ax.text(k, v - KELVIN + 0.3, f"{v - KELVIN:.2f} °C", ha="center")
    ax.set_ylabel("T [°C]"); ax.set_title("等溫黑體翻滾立方衛星（無反照）軌道平均溫度")
    return CaseResult(
        "V16", "整機模型組裝檢查：等溫黑體翻滾立方衛星", "D 模型一致性",
        "黑體等溫球之軌道平均能量平衡（Gilmore ch.2 手算公式）；f_E 用 V11 解析式、F̄ 用球體視角因子",
        "高導熱使整機等溫，以完整的 6 面＋內部元件模型（含內部輻射與軌道熱負載表）計算軌道平均穩態，與手算比較。",
        [Metric("溫度差", Tn - T_hand, 0.1, "K"), Metric("節點間溫差", spread, 0.05, "K")], fig)


@case
def v17_energy_conservation():
    from .cubesat import CubeSatConfig, simulate_cubesat
    from .rocket import RocketThermalConfig, simulate_rocket
    r1 = simulate_cubesat(CubeSatConfig(n_orbits=4))
    r2 = simulate_rocket(RocketThermalConfig())
    e1 = r1.transient.energy
    e2 = r2.transient.energy
    fig = P.new_figure(8, 3.5)
    ax = fig.add_subplot(111)
    lab = ["立方衛星 4 圈", "火箭飛行"]
    ax.bar(np.arange(2) - 0.18, [e1["stored_J"] / 1e3, e2["stored_J"] / 1e3], 0.36, color="0.6", label="內能變化 ΣCΔT")
    ax.bar(np.arange(2) + 0.18, [e1["external_in_J"] / 1e3, e2["external_in_J"] / 1e3], 0.36, color=P.PALETTE[0],
           label="淨輸入能量 ∫P dt")
    ax.set_xticks(range(2), lab); ax.set_ylabel("能量 [kJ]"); ax.legend(); ax.set_title("全模型能量守恆")
    return CaseResult(
        "V17", "全模型能量守恆（立方衛星、火箭）", "D 模型一致性",
        "第一定律：Σ C ΔT = ∫(負載 + 邊界淨熱流) dt", "以預設立方衛星與火箭模型之完整暫態計算檢查能量閉合。",
        [Metric("立方衛星相對不平衡", e1["relative_imbalance"], 1e-3), Metric("火箭相對不平衡", e2["relative_imbalance"], 1e-3)], fig)


@case
def v18_variable_capacitance():
    """Temperature-dependent specific heat: lumped node C(T) = C0 (1 + b (T - T0)) heated by constant Q."""
    C0, b, Q, T0, t_end = 1000.0, 1.0e-3, 500.0, 300.0, 1000.0

    def exact(t):
        return T0 + (-1.0 + np.sqrt(1.0 + 2.0 * b * Q * t / C0)) / b

    errs = {}
    res = {}
    for dt in (4.0, 2.0, 1.0):
        net = ThermalNetwork("cvar")
        net.add_node("m", C0, T0, Q=Q, C_of_T=lambda T: C0 * (1.0 + b * (T - T0)))
        r = net.transient(t_end, dt)
        errs[dt] = float(np.max(np.abs(r.T_K("m") - exact(r.t))))
        res[dt] = r
    order = math.log(errs[2.0] / errs[1.0], 2)
    r = res[1.0]
    fig = P.new_figure(9, 3.6)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(r.t, exact(r.t) - KELVIN, "k-", lw=2.5, alpha=0.35, label="解析解")
    ax1.plot(r.t[::40], r.T_C("m")[::40], "o", ms=4, color=P.PALETTE[0], label="BDF2 Δt=1 s")
    ax1.set_xlabel("時間 [s]"); ax1.set_ylabel("溫度 [°C]"); ax1.legend(); ax1.set_title("C(T) 隨溫度增加 41%")
    d = sorted(errs)
    ax2.loglog(d, [errs[k] for k in d], "o-", color=P.PALETTE[1], label="最大誤差")
    ax2.loglog(d, [errs[1.0] * k for k in d], "k--", lw=0.8, label="1 階參考線")
    ax2.set_xlabel("Δt [s]"); ax2.set_ylabel("最大誤差 [K]"); ax2.legend(); ax2.set_title(f"收斂階數 {order:.2f}")
    return CaseResult(
        "V18", "溫度相依比熱（集總節點、定熱源）", "A 解析解",
        "∫C(T)dT = Q t，C = C0[1 + b(T−T0)] ⇒ T − T0 = (√(1 + 2bQt/C0) − 1)/b",
        "比熱隨溫度線性增加（1000 s 內升溫約 414 K，比熱增加 41%）。求解器每步以步初溫度更新熱容，"
        "預期為 1 階時間精度；同時檢查能量帳 ΣCΔT 與 ∫Q dt 一致。",
        [Metric("最大誤差 (Δt=1 s)", errs[1.0], 0.5, "K"),
         Metric("收斂階數", order, (0.85, 1.25), mode="range"),
         Metric("能量相對不平衡", r.energy["relative_imbalance"], 1e-3)], fig)


@case
def v19_flight_nasa_tn_d888():
    """Measured free-flight skin temperatures (NASA TN D-888, 15 deg cone, Mach up to 5.2)."""
    from .flightdata import REFERENCE, fig_d888, simulate_d888
    r = simulate_d888()
    s65, s29 = r.stats["6.5"], r.stats["29"]
    return CaseResult(
        "V19", "實測飛行資料：NASA 15° 圓錐蒙皮溫度（Mach 1–5.2）", "M 實測資料",
        REFERENCE,
        f"以報告量測的 Mach 數與高度歷時（圖 2、3 數位化）驅動模型，計算 Inconel 蒙皮（0.027 in、ε=0.3）"
        f"在距尖端 6.5 in（層流）與 29 in（紊流）的溫度，與圖 4(a) 量測值比較。初始溫度取 t={r.t0:g} s 量測值 "
        f"{r.T0_C:.1f} °C；大氣用 USSA‑1976（報告使用當日探空資料）。判定準則在比對前訂定：最大誤差 ≤ 25 K、"
        f"RMS ≤ 15 K（約等於報告自身理論計算的 40 °F 誤差）。數位化誤差約 ±0.1 s、±3 K。"
        f"平均偏差：站 6.5 in {s65['mean']:+.1f} K、站 29 in {s29['mean']:+.1f} K（模型偏熱）。"
        f"站 29 in 的最大誤差出現在 t={s29['t_max']:.1f} s 的急升段（量測升溫率約 {s29['slope_at_max']:.0f} K/s，"
        f"相當於模型提前約 {s29['lag_equiv']:.2f} s）；t ≥ 19 s 之後誤差在 {s29['max_after19']:.0f} K 以內。",
        [Metric("站 6.5 in 最大誤差", s65["max_abs"], 25.0, "K"),
         Metric("站 6.5 in RMS", s65["rms"], 15.0, "K"),
         Metric("站 29 in 最大誤差", s29["max_abs"], 25.0, "K"),
         Metric("站 29 in RMS", s29["rms"], 15.0, "K")], fig_d888(r))


@case
def v20_minxss_on_orbit():
    """MinXSS-1 on-orbit temperature ranges (measured telemetry) vs this program's untuned model."""
    from .minxss import ASSUMPTIONS, REFERENCE, fig_minxss, simulate_minxss
    r = simulate_minxss()
    d = np.array([x["d_mid"] for x in r.rows])
    dp = np.array([x["d_mid_paper"] for x in r.rows])
    rms = float(np.sqrt(np.mean(d ** 2)))
    frac = float(np.mean(np.abs(d) <= 10.0))
    worst = max(r.rows, key=lambda x: abs(x["d_mid"]))
    return CaseResult(
        "V20", "實測在軌資料：MinXSS-1 3U 立方衛星（ISS 軌道、對日指向）", "M 實測資料",
        REFERENCE,
        "以論文附錄的幾何、塗層、熱負載與熱導建立本程式的 MinXSS-1 模型，不依飛行資料調參，比較冷（β≈1°）與熱"
        "（β≈75°）工況下 5 個子系統的在軌溫度範圍（論文圖 18）。判定準則在比對前訂定，採論文的 10 °C『可接受』門檻："
        f"溫度範圍中點差的 RMS ≤ 10 K，且至少 70% 的比較在 10 K 內。結果：本程式平均偏冷 {-d.mean():.1f} K，"
        f"最大差在{'冷' if worst['case'] == 'cold' else '熱'}工況 {worst['item']}（{worst['d_mid']:+.1f} K）。"
        f"對照：論文以熱平衡試驗調參後的 Thermal Desktop 模型 RMS {np.sqrt(np.mean(dp ** 2)):.1f} K、"
        f"{int(np.sum(np.abs(dp) <= 10))}/{len(dp)} 在 10 K 內。主要差異來源：本程式每面只有一個節點"
        "（太陽能板與結構合併、展開式板未建模），且未含黑色陽極處理的導軌與儀器開孔。"
        "假設：" + "；".join(ASSUMPTIONS),
        [Metric("中點差 RMS", rms, 10.0, "K"),
         Metric("中點差 ≤ 10 K 的比例", frac, (0.7, 1.0), mode="range")], fig_minxss(r))


@case
def v21_minxss_calibrated_holdout():
    """MinXSS-1: calibrate on the cold case, check the untouched hot case."""
    from .minxss import CAL_BOUNDS, REFERENCE, fig_minxss, simulate_minxss_calibrated
    r = simulate_minxss_calibrated()
    hot = np.array([x["d_mid"] for x in r.rows if x["case"] == "hot"])
    cold = np.array([x["d_mid"] for x in r.rows if x["case"] == "cold"])
    p = r.params
    pinned = [k for k, (lo, hi) in CAL_BOUNDS.items() if min(abs(p[k] - lo), abs(p[k] - hi)) < 1e-3 * (hi - lo)]
    fig = fig_minxss(r, model_label="本程式（冷工況校準後）",
                     title="MinXSS-1：以冷工況校準、熱工況獨立檢驗")
    return CaseResult(
        "V21", "實測在軌資料：MinXSS-1 校準後交叉驗證（冷工況校準 → 熱工況預測）", "M 實測資料",
        REFERENCE,
        "模型結構改進：機身太陽能板改為獨立節點，以 Delrin 墊圈熱導 0.2 W/K（論文表 7）接到 +X 結構板。"
        "此改進是在看到 V20 結果後加入的。接著只用冷工況（β≈1°）的 10 個溫度端點，以 Nelder–Mead 校準 3 個參數"
        "（事先訂定的物理範圍：黑色導軌面積比 0–0.3、面板間熱導 0.1–3 W/K、內部安裝熱導倍率 0.3–3），"
        "熱工況（β≈75°）完全不參與校準，作為獨立檢驗；判定準則同 V20，只用熱工況評分。"
        f"校準結果：導軌面積比 {p['rail_frac']:.2f}、面板間熱導 {p['G_edge']:.2f} W/K、內部熱導倍率 {p['G_int_mult']:.2f}"
        f"（{r.evaluations} 次模擬）。訓練（冷工況）中點差 RMS {np.sqrt(np.mean(cold ** 2)):.1f} K，"
        f"{int(np.sum(np.abs(cold) <= 10))}/5 在 10 K 內。"
        + (f"注意：{'、'.join(pinned)} 停在範圍邊界，表示在合理參數內無法完全解釋冷工況，模型結構仍有不足。" if pinned else ""),
        [Metric("熱工況（獨立）中點差 RMS", float(np.sqrt(np.mean(hot ** 2))), 10.0, "K"),
         Metric("熱工況（獨立）≤ 10 K 的比例", float(np.mean(np.abs(hot) <= 10.0)), (0.7, 1.0), mode="range")], fig)


def run_all(progress=None) -> List[CaseResult]:
    out = []
    for k, fn in enumerate(CASES):
        t = time.time()
        r = fn()
        r.runtime = time.time() - t
        out.append(r)
        if progress:
            progress(k + 1, len(CASES), r)
    return out
