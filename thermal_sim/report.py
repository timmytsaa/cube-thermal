"""Self-contained HTML verification & validation report (figures embedded as PNG data URIs)."""
from __future__ import annotations

import base64
import copy
import datetime as _dt
import html
import io
import json
import os

import numpy as np

from . import __version__
from . import plotting as P


def _png(fig, dpi=110):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_twin_demo(n_orbits=4, dt=30.0, max_iter=60):
    """Correlation-method demonstration (twin experiment) with known truth."""
    from .correlation import calibrate, compare, make_twin_test, read_test_csv
    from .cubesat import CubeSatConfig, simulate_cubesat
    import tempfile
    base = CubeSatConfig(n_orbits=n_orbits, dt=dt)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "twin.csv")
        truth = make_twin_test(base, p)
        tt, tT = read_test_csv(p)
    mapping = {s: s for s in tT}

    def run(x):
        c = copy.deepcopy(base)
        c.G_edge, c.eps_internal = float(x[0]), float(x[1])
        r = simulate_cubesat(c)
        return r.transient.t, {n: r.transient.T_C(n) for n in r.transient.names}

    mt, mT = run([base.G_edge, base.eps_internal])
    c_nom = compare(mt, mT, tt, tT, mapping)
    out = calibrate(run, tt, tT, mapping, [base.G_edge, base.eps_internal], [0.15, 0.15],
                    [(0.01, 10.0), (0.05, 1.0)], max_iter=max_iter)
    mt, mT = run(out["x"])
    c_cal = compare(mt, mT, tt, tT, mapping)
    fig = P.new_figure(10, 7)
    sub = fig.subfigures(2, 1, height_ratios=[1, 1])
    P.fig_correlation(c_nom, fig=sub[0])
    P.fig_correlation(c_cal, fig=sub[1])
    sub[0].suptitle("校準前（標稱參數）", x=0.02, ha="left", fontsize=10)
    sub[1].suptitle("校準後（Nelder–Mead）", x=0.02, ha="left", fontsize=10)
    return dict(truth=truth, nominal=dict(G_edge=base.G_edge, eps_internal=base.eps_internal),
                recovered=dict(G_edge=float(out["x"][0]), eps_internal=float(out["x"][1])),
                rms_nominal=c_nom["overall"]["rms"], rms_calibrated=c_cal["overall"]["rms"],
                evaluations=out["evaluations"], fig=fig, noise=0.3)


CSS = """
<style>
/* Layout: single reading column; summary strip + verdict table, then one section per case with metric table and figure plate. */
:root{
  --ground:#f3f5f7; --surface:#ffffff; --ink:#16202a; --ink-2:#4a5866; --rule:#d6dde4;
  --accent:#c4501a; --accent-ink:#ffffff; --cool:#1d6b8c; --pass:#1f7a46; --fail:#b42318; --plate:#ffffff;
  --chip:#e8edf2;
  --f-body:"Noto Sans TC","Microsoft JhengHei","PingFang TC",system-ui,sans-serif;
  --f-data:"IBM Plex Mono",ui-monospace,Consolas,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --ground:#0f151b; --surface:#16202a; --ink:#e7edf2; --ink-2:#9fb0bf; --rule:#2b3946;
  --accent:#f0874f; --accent-ink:#1a0d05; --cool:#5fb4d6; --pass:#5cc98a; --fail:#ff7b6e; --plate:#ffffff; --chip:#22303c; color-scheme:dark}}
:root[data-theme="dark"]{
  --ground:#0f151b; --surface:#16202a; --ink:#e7edf2; --ink-2:#9fb0bf; --rule:#2b3946;
  --accent:#f0874f; --accent-ink:#1a0d05; --cool:#5fb4d6; --pass:#5cc98a; --fail:#ff7b6e; --plate:#ffffff; --chip:#22303c; color-scheme:dark}
body{background:var(--ground);color:var(--ink);font-family:var(--f-body);font-size:15px;line-height:1.65}
.wrap{max-width:1080px;margin:0 auto;padding-block:32px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:28px}
header{display:grid;gap:10px}
.eyebrow{font-family:var(--f-data);font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--cool)}
h1{font-size:clamp(24px,4vw,34px);line-height:1.25;margin:0;text-wrap:balance;font-weight:700}
h2{font-size:20px;margin:0;text-wrap:balance}
h3{font-size:17px;margin:0;text-wrap:balance}
p{margin:0;max-width:68ch}
.lede{color:var(--ink-2)}
.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.stat{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:12px 14px;display:grid;gap:2px}
.stat b{font-family:var(--f-data);font-size:24px;font-variant-numeric:tabular-nums}
.stat span{font-size:12px;color:var(--ink-2)}
.stat.ok b{color:var(--pass)}
.stat.bad b{color:var(--fail)}
.tbl{overflow-x:auto;background:var(--surface);border:1px solid var(--rule);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{font-size:12px;color:var(--ink-2);font-weight:600;letter-spacing:.03em;background:var(--chip)}
tr:last-child td{border-bottom:0}
td.num{font-family:var(--f-data);font-variant-numeric:tabular-nums;white-space:nowrap}
a{color:var(--cool)}
a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.v{font-family:var(--f-data);font-size:12px;font-weight:600;padding:2px 8px;border-radius:99px;white-space:nowrap;display:inline-block}
.v.pass{color:var(--pass);border:1px solid currentColor}
.v.fail{color:var(--fail);border:1px solid currentColor}
.cat{font-family:var(--f-data);font-size:12px;color:var(--ink-2);white-space:nowrap}
section.case{display:grid;gap:12px;padding-top:22px;border-top:1px solid var(--rule)}
.case-head{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:baseline}
.case-head .id{font-family:var(--f-data);color:var(--accent);font-weight:600}
.ref{font-size:13px;color:var(--ink-2);max-width:none}
.ref b{color:var(--ink);font-weight:600}
figure{margin:0;background:var(--plate);border:1px solid var(--rule);border-radius:6px;padding:8px;overflow-x:auto}
figure img{display:block;max-width:100%;height:auto;margin:0 auto}
.note{background:var(--surface);border:1px solid var(--rule);border-left:4px solid var(--accent);border-radius:6px;padding:14px 16px;display:grid;gap:8px}
.note ul{margin:0;padding-left:20px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
.cols>div{min-width:0}
footer{font-size:12px;color:var(--ink-2);font-family:var(--f-data)}
code{font-family:var(--f-data);font-size:.92em;background:var(--chip);padding:1px 5px;border-radius:4px}
</style>
"""

CAT_TEXT = {"A": "解析解驗證", "B": "標準／文獻基準", "C": "獨立方法交叉比對", "D": "整機模型一致性",
            "M": "實測資料驗證"}
CAT_ORDER = "ABCDM"


def build_html(results, twin=None, title="Cube Thermal 驗證報告") -> str:
    e = html.escape
    n_pass = sum(r.passed for r in results)
    cats = {}
    for r in results:
        cats.setdefault(r.category[0], []).append(r)
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [f"<title>{e(title)}</title>", '<meta name="claude:viewport-fit-sides" content="cover">',
           '<link rel="preconnect" href="https://fonts.googleapis.com">',
           '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Noto+Sans+TC:wght@400;600;700&display=swap">',
           CSS, '<div class="wrap">']
    out.append(f"""<header>
<div class="eyebrow">Verification &amp; Validation · thermal_sim v{__version__}</div>
<h1>立方衛星與火箭熱平衡模擬器：驗證報告</h1>
<p class="lede">本報告以可重現的數值實驗檢驗模擬器的每一個物理模組：節點網路求解器、輻射交換、軌道熱環境、壁面傳導、標準大氣、彈道與氣動加熱。
每個案例都把程式結果與獨立的「可信賴結果」比較（精確解析解、官方標準表列值、文獻型錄值、或獨立的數值方法），並列出量化誤差與容許值。</p>
</header>""")
    out.append('<div class="strip">')
    out.append(f'<div class="stat {"ok" if n_pass == len(results) else "bad"}"><b>{n_pass}/{len(results)}</b><span>案例通過</span></div>')
    for k in CAT_ORDER:
        if k in cats:
            out.append(f'<div class="stat"><b>{len(cats[k])}</b><span>{k}　{CAT_TEXT[k]}</span></div>')
    if twin:
        out.append(f'<div class="stat"><b>{twin["rms_calibrated"]:.2f} K</b><span>雙生試驗校準後 RMS（雜訊 {twin["noise"]} K）</span></div>')
    out.append("</div>")
    # summary table
    out.append('<div class="tbl"><table><thead><tr><th>ID</th><th>案例</th><th>類別</th><th>主要指標</th><th>判定</th></tr></thead><tbody>')
    for r in results:
        m = r.metrics[0]
        out.append(f'<tr><td class="num"><a href="#{r.cid.lower()}">{r.cid}</a></td><td>{e(r.title)}</td><td class="cat">{e(r.category)}</td>'
                   f'<td class="num">{e(m.name)}: {m.value:.3g} {e(m.unit)}</td>'
                   f'<td><span class="v {"pass" if r.passed else "fail"}">{"通過" if r.passed else "未通過"}</span></td></tr>')
    out.append("</tbody></table></div>")
    # scope note
    out.append("""<div class="note"><h2>「驗證」在這裡代表什麼</h2>
<div class="cols"><div><p><b>已完成（本報告）</b></p><ul>
<li><b>A 解析解驗證</b>：求解器對精確解的誤差與時間收斂階數（Euler 1 階、BDF2 2 階）。</li>
<li><b>B 標準／文獻基準</b>：USSA‑1976 官方表列值、Howell 視角因子型錄、ISS 地影時間。</li>
<li><b>C 交叉比對</b>：駐點加熱 Fay–Riddell 對照兩條以震波管試驗擬合的經驗式；圓錐流場對照相似律。</li>
<li><b>D 整機一致性</b>：完整立方衛星模型 vs. 手算能量平衡、全模型能量守恆。</li>
<li><b>M 實測資料</b>：NASA TN D‑888 火箭自由飛行的蒙皮溫度量測（圖表數位化），以及 MinXSS-1 立方衛星在軌溫度（論文圖 18）。</li></ul></div>
<div><p><b>實測比對的結論</b></p><ul>
<li>MinXSS-1 未調參模型偏冷約 15–20 K：簡化模型需以<b>熱平衡試驗</b>或在軌遙測調整 α/ε、接觸熱導、元件功耗等參數。</li>
<li>程式已內建比對流程：匯入 CSV → 指定感測器對應節點 → 計算平均ΔT、σ、RMS → 依準則判定（預設 |ΔT̄|≤2 K、σ≤3 K）→ 自動校準不確定參數。</li>
<li>下方 E 節以「雙生試驗」示範此流程能找回已知真值；它不是真實試驗資料。</li></ul></div></div></div>""")
    for k in CAT_ORDER:
        if k not in cats:
            continue
        for r in cats[k]:
            out.append(f'<section class="case" id="{r.cid.lower()}"><div class="case-head"><span class="id">{r.cid}</span>'
                       f'<h3>{e(r.title)}</h3><span class="cat">{e(r.category)}</span>'
                       f'<span class="v {"pass" if r.passed else "fail"}">{"通過" if r.passed else "未通過"}</span></div>')
            out.append(f'<p class="ref"><b>參考依據</b>　{e(r.reference)}</p><p>{e(r.description)}</p>')
            out.append('<div class="tbl"><table><thead><tr><th>指標</th><th>結果</th><th>容許</th><th>判定</th></tr></thead><tbody>')
            for m in r.metrics:
                out.append(f'<tr><td>{e(m.name)}</td><td class="num">{m.value:.4g} {e(m.unit)}</td><td class="num">{e(m.tol_text())}</td>'
                           f'<td><span class="v {"pass" if m.passed else "fail"}">{"✓" if m.passed else "✗"}</span></td></tr>')
            out.append("</tbody></table></div>")
            if r.fig is not None:
                out.append(f'<figure><img alt="{e(r.cid)} {e(r.title)}" src="data:image/png;base64,{_png(r.fig)}"></figure>')
            out.append("</section>")
    if twin:
        t, rc, nm = twin["truth"], twin["recovered"], twin["nominal"]
        out.append(f"""<section class="case" id="e1"><div class="case-head"><span class="id">E1</span><h3>相關性與校準流程示範（雙生試驗）</h3>
<span class="cat">E 方法示範</span></div>
<p>以「真值」模型（G_edge 與 ε_internal 偏離標稱值）產生 6 個感測器、每 60 s 取樣並加入 {twin['noise']} K 高斯雜訊的合成試驗資料，
再從標稱參數出發，以 Nelder–Mead 自動校準。若流程正確，應找回真值且殘差降到雜訊水準。<b>此資料為合成，僅示範方法。</b></p>
<div class="tbl"><table><thead><tr><th>參數</th><th>標稱（起點）</th><th>真值</th><th>校準結果</th></tr></thead><tbody>
<tr><td>相鄰面板導熱 G_edge [W/K]</td><td class="num">{nm['G_edge']:.3f}</td><td class="num">{t['G_edge']:.3f}</td><td class="num">{rc['G_edge']:.3f}</td></tr>
<tr><td>內部發射率 ε_internal</td><td class="num">{nm['eps_internal']:.3f}</td><td class="num">{t['eps_internal']:.3f}</td><td class="num">{rc['eps_internal']:.3f}</td></tr>
<tr><td>RMS(模型−試驗) [K]</td><td class="num">{twin['rms_nominal']:.2f}</td><td class="num">≈ {twin['noise']}（雜訊）</td><td class="num">{twin['rms_calibrated']:.2f}</td></tr>
</tbody></table></div>
<figure><img alt="雙生試驗校準前後比較" src="data:image/png;base64,{_png(twin['fig'])}"></figure></section>""")
    out.append(f'<footer>產生時間 {now} · thermal_sim v{__version__} · 以 <code>python -m thermal_sim validate</code> 重現</footer></div>')
    return "\n".join(out)


def write_validation_report(out_dir: str, results=None, twin: bool | dict = True) -> str:
    """Run (or reuse) the V&V cases and write index.html, figures/*.png and summary.json."""
    from .validation import run_all
    os.makedirs(out_dir, exist_ok=True)
    results = results or run_all()
    tw = run_twin_demo() if twin is True else (twin or None)
    figdir = os.path.join(out_dir, "figures")
    os.makedirs(figdir, exist_ok=True)
    for r in results:
        if r.fig is not None:
            r.fig.savefig(os.path.join(figdir, f"{r.cid}.png"), dpi=200, bbox_inches="tight", facecolor="white")
    if tw:
        tw["fig"].savefig(os.path.join(figdir, "E1_twin_experiment.png"), dpi=200, bbox_inches="tight", facecolor="white")
    summary = [dict(id=r.cid, title=r.title, category=r.category, reference=r.reference, passed=r.passed,
                    metrics=[dict(name=m.name, value=float(m.value), tol=m.tol if m.mode != "range" else list(m.tol),
                                  unit=m.unit, passed=m.passed) for m in r.metrics]) for r in results]
    if tw:
        summary.append(dict(id="E1", title="twin experiment", truth=tw["truth"], recovered=tw["recovered"],
                            rms_nominal=tw["rms_nominal"], rms_calibrated=tw["rms_calibrated"]))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_html(results, tw))
    return path
