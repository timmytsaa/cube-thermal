"""One-page results showcase (for GitHub Pages or sharing).

    python -m thermal_sim showcase --out docs [--validation validation_report]
                                   [--repo https://github.com/<user>/cube-thermal]
                                   [--site https://<user>.github.io/cube-thermal/]

Runs the representative CubeSat cases (cold / nominal / hot) and the default sounding rocket,
saves the figures next to the page, copies the V&V report into <out>/validation/ and writes
<out>/index.html.  `build_showcase_html(data, standalone=False)` returns the same page as an
HTML fragment (no <html>/<head>/<body>), which is what the claude.ai artifact publisher expects.
"""
from __future__ import annotations

import datetime as _dt
import html
import json
import os

from . import __version__
from . import plotting as P
from .report import CSS as REPORT_CSS

NODE_ZH = {"+X": "+X 面板", "-X": "−X 面板", "+Y": "+Y 面板", "-Y": "−Y 面板", "+Z": "+Z 端面", "-Z": "−Z 端面",
           "Electronics stack": "電子模組堆疊", "Battery": "電池", "Payload": "酬載"}
STATION_ZH = {"Nose tip (stagnation)": "鼻錐尖端（駐點）", "Nose cone (x=0.30 m)": "鼻錐錐面（x = 0.30 m）",
              "Payload bay (x=1.0 m)": "酬載艙（x = 1.0 m）", "Aft body (x=2.5 m)": "後段箭體（x = 2.5 m）",
              "Payload (avionics / CubeSat)": "酬載（航電／立方衛星）"}
MAT_ZH = {"Stainless 304": "不鏽鋼 304", "GFRP / fiberglass": "玻璃纖維 GFRP", "Al 6061-T6": "鋁 6061-T6",
          "CFRP (through-thickness)": "碳纖維 CFRP"}
ATT_ZH = {"nadir": "對地指向", "sun": "對日指向", "inertial": "慣性指向", "tumble": "翻滾"}
NOMINAL = "標稱工況（β 30°）"

EXTRA_CSS = """
<style>
:root{--warn:#9a5b00;--warn-bg:#fdf3e2;--plate-ink:#4a5866}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--warn:#f2b45a;--warn-bg:#2b2112}}
:root[data-theme="dark"]{--warn:#f2b45a;--warn-bg:#2b2112}
.links{display:flex;flex-wrap:wrap;gap:10px}
.links a{display:inline-flex;align-items:center;gap:6px;padding:7px 14px;border:1px solid var(--rule);border-radius:6px;
  background:var(--surface);color:var(--ink);text-decoration:none;font-size:14px}
.links a.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-ink);font-weight:600}
.links a:hover{border-color:var(--accent)}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;padding-block:10px;border-block:1px solid var(--rule)}
nav.toc a{text-decoration:none}
.strip{grid-template-columns:repeat(auto-fit,minmax(176px,1fr))}
.stat b{white-space:nowrap;font-size:22px}
.stat.warn b{color:var(--warn)}
.stat small{font-size:12px;color:var(--ink-2)}
section.block{display:grid;gap:16px;padding-top:8px}
section.block>h2{font-size:22px}
.spec{display:flex;flex-wrap:wrap;gap:6px}
.spec span{font-size:13px;background:var(--chip);border-radius:4px;padding:2px 8px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.grid2>figure{min-width:0}
figure{display:grid;gap:6px}
figcaption{font-size:13px;color:var(--plate-ink);padding:0 4px 2px}
.v.warn{color:var(--warn);border:1px solid currentColor}
.finding{background:var(--warn-bg);border:1px solid var(--rule);border-radius:6px;padding:12px 16px;display:grid;gap:6px}
.finding ul{margin:0;padding-left:20px}
pre{margin:0;background:var(--chip);border-radius:6px;padding:12px 14px;overflow-x:auto;font-family:var(--f-data);font-size:13px;line-height:1.55}
td.dim{color:var(--ink-2)}
</style>
"""


def _m(x, nd=1):
    """Number with a real minus sign."""
    return f"{x:.{nd}f}".replace("-", "−")


def cubesat_cases():
    from .cubesat import CubeSatConfig
    nom = CubeSatConfig(name="3U 對地指向 標稱工況")
    hot = CubeSatConfig(name="3U 熱工況 (高β, hot)", beta_deg=70.0, env_case="hot")
    cold = CubeSatConfig(name="3U 冷工況 (β=0, cold, 酬載關機)", beta_deg=0.0, env_case="cold")
    for c in cold.components:
        if c.name == "Payload":
            c.power = 0.0
    return {"冷工況（β 0°、酬載關機）": cold, NOMINAL: nom, "熱工況（β 70°）": hot}


def _violations(rows):
    out = []
    for r in rows:
        if r["within_limits"] is False:
            name = NODE_ZH.get(r["node"], r["node"])
            if r["min"] < r["limit_min"]:
                out.append(f"{name}最低 {_m(r['min'])} °C（下限 {r['limit_min']} °C）")
            if r["max"] > r["limit_max"]:
                out.append(f"{name}最高 {_m(r['max'])} °C（上限 {r['limit_max']} °C）")
    return out


def run_showcase(out_dir="docs", validation_dir="validation_report", gif=True, progress=print):
    """Run the showcase cases, save figures into out_dir/figures and return the page data."""
    from .cubesat import simulate_cubesat
    from .environment import ENV_PRESETS
    from .rocket import RocketThermalConfig, simulate_rocket

    figdir = os.path.join(out_dir, "figures")
    os.makedirs(figdir, exist_ok=True)

    def save(fig, name):
        fig.savefig(os.path.join(figdir, name), dpi=150, bbox_inches="tight", facecolor="white")
        progress(f"   figures/{name}")

    progress("CubeSat cases ...")
    cases = {k: simulate_cubesat(c) for k, c in cubesat_cases().items()}
    nom = cases[NOMINAL]
    save(P.fig_cubesat_temperatures(nom), "cubesat_temperatures.png")
    save(P.fig_orbit_3d(nom), "cubesat_orbit.png")
    save(P.fig_cubesat_fluxes(nom), "cubesat_fluxes.png")
    save(P.fig_case_envelope(cases), "cubesat_envelope.png")
    if gif:
        P.export_cubesat_gif(nom, os.path.join(figdir, "cubesat_body.gif"))
        progress("   figures/cubesat_body.gif")
    else:
        save(P.fig_cubesat_3d(nom), "cubesat_body.png")

    progress("Rocket ...")
    rcfg = RocketThermalConfig()
    rk = simulate_rocket(rcfg)
    save(P.fig_trajectory(rk.trajectory), "rocket_trajectory.png")
    save(P.fig_rocket_heating(rk), "rocket_heating.png")
    save(P.fig_rocket_wall_temps(rk), "rocket_walls.png")
    save(P.fig_rocket_wall_profile(rk, 1), "rocket_profile_cone.png")

    progress("Flight data (NASA TN D-888) ...")
    from .flightdata import fig_d888, simulate_d888
    flight = simulate_d888()
    save(fig_d888(flight), "flight_d888.png")
    progress("MinXSS-1 on-orbit comparison ...")
    from .minxss import fig_minxss, simulate_minxss
    mx = simulate_minxss()
    save(fig_minxss(mx), "minxss_onorbit.png")
    from .minxss import simulate_minxss_calibrated
    mxc = simulate_minxss_calibrated()
    save(fig_minxss(mxc, model_label="本程式（冷工況校準後）", title="MinXSS-1：以冷工況校準、熱工況獨立檢驗"),
         "minxss_calibrated.png")

    # ---- validation (reuse an existing report, otherwise run it)
    vdst = os.path.join(out_dir, "validation")
    os.makedirs(vdst, exist_ok=True)
    vsum = os.path.join(validation_dir, "summary.json") if validation_dir else None
    if not (vsum and os.path.exists(vsum)):
        from .report import write_validation_report
        progress("Validation (no existing report found) ...")
        write_validation_report(validation_dir or vdst)
        vsum = os.path.join(validation_dir or vdst, "summary.json")
    with open(vsum, encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(validation_dir or vdst, "index.html"), encoding="utf-8") as f:
        vhtml = f.read()
    with open(os.path.join(vdst, "index.html"), "w", encoding="utf-8") as f:
        f.write(standalone(vhtml))
    with open(os.path.join(vdst, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ---- page data
    c = nom.config
    panels = [r for r in nom.summary_table() if r["limit_min"] is None]
    case_rows = []
    for k, r in cases.items():
        rows = r.summary_table()
        pn = [x for x in rows if x["limit_min"] is None]
        cp = [x for x in rows if x["limit_min"] is not None]
        env = ENV_PRESETS[r.config.env_case]
        case_rows.append(dict(label=k, env=env, period=r.period / 60, eclipse=float(r.fluxes["eclipse"].mean()),
                              panel=(min(x["min"] for x in pn), max(x["max"] for x in pn)),
                              comp=(min(x["min"] for x in cp), max(x["max"] for x in cp)),
                              violations=_violations(rows)))
    tj = rk.trajectory
    battery = next(x for x in nom.summary_table() if x["node"] == "Battery")
    cone = next(x for x in rk.summary_table() if x["node"].startswith("Nose cone"))
    return dict(
        version=__version__, generated=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        gif=gif,
        cubesat=dict(config=c, rows=nom.summary_table(), period=nom.period / 60,
                     eclipse=float(nom.fluxes["eclipse"].mean()), conv=nom.periodic_convergence(),
                     imbalance=nom.transient.energy["relative_imbalance"],
                     panel=(min(x["min"] for x in panels), max(x["max"] for x in panels)), battery=battery),
        cases=case_rows,
        rocket=dict(config=rcfg, rows=rk.summary_table(), apogee=tj.apogee, vmax=float(tj.V.max()),
                    mmax=float(tj.mach.max()), qmax=float(tj.qdyn.max()), t_apogee=float(tj.t[-1]),
                    isp=rcfg.rocket.isp(), imbalance=rk.transient.energy["relative_imbalance"], cone=cone),
        validation=summary,
        flight=dict(stats=flight.stats, regimes=flight.regimes, t0=flight.t0, T0_C=flight.T0_C, t1=float(flight.t[-1])),
        minxss=mx.rows,
        minxss_cal=dict(params=mxc.params, rows=mxc.rows, evaluations=mxc.evaluations),
    )


def standalone(fragment: str, lang="zh-Hant") -> str:
    """Wrap a page fragment (title/meta/link/style + body content) into a full HTML document."""
    marker = '<div class="wrap">'
    i = fragment.find(marker)
    head, body = (fragment[:i], fragment[i:]) if i > 0 else ("", fragment)
    reset = ("<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);"
             "padding-bottom:env(safe-area-inset-bottom,0px)}body{margin:0;font:14px system-ui,sans-serif}"
             "img{max-width:100%}[hidden]{display:none!important}</style>")
    return (f'<!doctype html>\n<html lang="{lang}">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            f"{reset}\n{head}\n</head>\n<body>\n{body}\n</body>\n</html>\n")


def _pill(ok):
    if ok is None:
        return '<span class="cat">—</span>'
    return '<span class="v pass">符合</span>' if ok else '<span class="v fail">超出</span>'


def build_showcase_html(d, repo_url=None, site_url=None, standalone_doc=True) -> str:
    e = html.escape
    cs, rk, val = d["cubesat"], d["rocket"], d["validation"]
    c, rc = cs["config"], rk["config"]
    vcases = [v for v in val if str(v.get("id", "")).startswith("V")]
    n_pass = sum(bool(v["passed"]) for v in vcases)
    twin = next((v for v in val if v.get("id") == "E1"), None)
    base = (site_url.rstrip("/") + "/") if site_url else ""
    vlink = f"{base}validation/index.html"
    out = ["<title>Cube Thermal 模擬結果</title>", '<meta name="claude:viewport-fit-sides" content="cover">',
           '<meta name="description" content="立方衛星與火箭熱平衡模擬器的代表性結果與驗證摘要">',
           '<link rel="preconnect" href="https://fonts.googleapis.com">',
           '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Noto+Sans+TC:wght@400;600;700&display=swap">',
           REPORT_CSS, EXTRA_CSS, '<div class="wrap">']

    # ---------------------------------------------------------------- header
    links = []
    if repo_url:
        links.append(f'<a class="primary" href="{e(repo_url)}">GitHub 原始碼</a>')
    links.append(f'<a href="{e(vlink)}">完整驗證報告（{len(vcases)} 案例）</a>')
    if repo_url:
        links.append(f'<a href="{e(repo_url.rstrip("/"))}/archive/refs/heads/main.zip">下載 ZIP</a>')
    out.append(f"""<header>
<div class="eyebrow">thermal_sim v{e(d['version'])} · 模擬結果總覽</div>
<h1>立方衛星與火箭熱平衡模擬結果</h1>
<p class="lede">這一頁整理 Cube Thermal 模擬器的代表性結果：3U 立方衛星在 {c.altitude_km:.0f} km 軌道上的溫度、冷熱工況包絡，
以及探空火箭上升段的氣動加熱與壁面溫度。最後是 {len(vcases)} 個驗證案例的摘要，其中包含一組 NASA 飛行實測資料。頁面上的數字與圖都由程式重新計算產生。</p>
<div class="links">{''.join(links)}</div>
</header>""")
    cone = rk["cone"]
    bat = cs["battery"]
    out.append('<div class="strip">')
    out.append(f'<div class="stat {"ok" if n_pass == len(vcases) else "warn"}"><b>{n_pass}/{len(vcases)}</b><span>驗證案例通過</span></div>')
    out.append(f'<div class="stat"><b>{_m(cs["panel"][0], 0)} ~ {_m(cs["panel"][1], 0)} °C</b><span>3U 面板溫度範圍（標稱工況）</span></div>')
    out.append(f'<div class="stat {"warn" if bat["within_limits"] is False else "ok"}"><b>{_m(bat["min"])} °C</b>'
               f'<span>電池最低溫（下限 {bat["limit_min"]} °C）</span></div>')
    out.append(f'<div class="stat"><b>{rk["apogee"] / 1e3:.1f} km</b><span>火箭最高點，最大馬赫 {rk["mmax"]:.2f}</span></div>')
    out.append(f'<div class="stat {"warn" if not cone["within_limits"] else "ok"}"><b>{_m(cone["T_out_max"], 0)} °C</b>'
               f'<span>鼻錐外壁最高溫（上限 {cone["limit_max"]:.0f} °C）</span></div>')
    out.append("</div>")
    out.append('<nav class="toc" aria-label="章節"><a href="#cubesat">立方衛星</a><a href="#cases">冷熱工況</a>'
               '<a href="#rocket">火箭</a><a href="#flight">飛行實測比對</a><a href="#minxss">衛星在軌比對</a>'
               '<a href="#validation">驗證</a>'
               '<a href="#run">自己執行</a></nav>')

    # ---------------------------------------------------------------- CubeSat
    faces = c.faces
    side_cells = faces["+X"].solar_cell_fraction if hasattr(faces["+X"], "solar_cell_fraction") else faces["+X"]["solar_cell_fraction"]
    coat = faces["+X"].coating if hasattr(faces["+X"], "coating") else faces["+X"]["coating"]
    comps = "、".join(f"{NODE_ZH.get(k.name, k.name)} {k.power:g} W" + (f"（加熱器 {k.heater_power:g} W，{k.heater_on_C:g}/{k.heater_off_C:g} °C 開/關）" if k.heater_power else "")
                     for k in c.components)
    out.append(f"""<section class="block" id="cubesat">
<h2>立方衛星：{e(c.size)}、{c.altitude_km:.0f} km、β {c.beta_deg:.0f}°、{ATT_ZH.get(c.attitude, c.attitude)}</h2>
<div class="spec"><span>面板 {e(c.panel_material)} {c.panel_thickness * 1000:g} mm</span><span>塗層 {e(coat)}</span>
<span>四個側面 {side_cells * 100:.0f}% 太陽電池，效率 {c.cell_efficiency * 100:.0f}%</span>
<span>軌道週期 {cs['period']:.1f} min</span><span>地影 {cs['eclipse'] * 100:.1f}%</span>
<span>模擬 {c.n_orbits} 圈，取最後一圈</span></div>
<p>內部元件：{e(comps)}。最後兩圈在同一軌道位置的溫差最大 {cs['conv']:.2f} K，已接近週期穩態；整段暫態的能量收支誤差 {abs(cs['imbalance']) * 100:.3f}%。</p>
<figure><img src="figures/cubesat_temperatures.png" alt="3U 立方衛星最後兩圈軌道的各節點溫度歷時">
<figcaption>各節點溫度歷時（最後兩圈，灰底為地影）。面板在進出地影時變化最大，內部元件因熱容較大而變化平緩。</figcaption></figure>
<div class="grid2">
<figure><img src="figures/{'cubesat_body.gif' if d['gif'] else 'cubesat_body.png'}" alt="3U 立方衛星機體溫度 3D 動畫">
<figcaption>機體表面溫度隨軌道位置變化（3D，一圈軌道）。</figcaption></figure>
<figure><img src="figures/cubesat_orbit.png" alt="軌道幾何與太陽方向">
<figcaption>軌道幾何、太陽方向與地影段。</figcaption></figure>
</div>""")
    out.append('<div class="tbl"><table><thead><tr><th>節點</th><th>最低 °C</th><th>最高 °C</th><th>平均 °C</th><th>容許範圍 °C</th><th>判定</th></tr></thead><tbody>')
    for r in cs["rows"]:
        lim = "—" if r["limit_min"] is None else f"{_m(r['limit_min'], 0)} ~ {_m(r['limit_max'], 0)}"
        out.append(f'<tr><td>{e(NODE_ZH.get(r["node"], r["node"]))}</td><td class="num">{_m(r["min"])}</td><td class="num">{_m(r["max"])}</td>'
                   f'<td class="num">{_m(r["mean"])}</td><td class="num dim">{lim}</td><td>{_pill(r["within_limits"])}</td></tr>')
    out.append("</tbody></table></div>")
    out.append("""<figure><img src="figures/cubesat_fluxes.png" alt="各面吸收的太陽、反照、地球紅外熱通量">
<figcaption>各面吸收的外部熱流：太陽直射、地球反照與地球紅外。</figcaption></figure></section>""")

    # ---------------------------------------------------------------- cases
    out.append("""<section class="block" id="cases"><h2>冷、標稱、熱工況比較</h2>
<p>熱設計要同時看最冷與最熱的情況。冷工況取 β 0°（地影最長）、低太陽常數與低反照、酬載關機；熱工況取 β 70°（幾乎全程日照）
與高太陽常數、高反照、高地球紅外。環境參數依 NASA/TM‑2001‑211221 的設計值。</p>
<figure><img src="figures/cubesat_envelope.png" alt="冷、標稱、熱三個工況的溫度包絡">
<figcaption>三個工況下各節點最後一圈的溫度範圍，黑色端線為元件容許上下限。</figcaption></figure>""")
    out.append('<div class="tbl"><table><thead><tr><th>工況</th><th>太陽常數／反照／地球紅外</th><th>地影</th>'
               '<th>面板 °C</th><th>內部元件 °C</th><th>超出容許</th></tr></thead><tbody>')
    for k in d["cases"]:
        env = k["env"]
        vio = "<br>".join(e(v) for v in k["violations"]) or '<span class="v pass">全部符合</span>'
        out.append(f'<tr><td>{e(k["label"])}</td><td class="num">{env.solar_flux:.0f} W/m² ／ {env.albedo:.2f} ／ {env.earth_ir:.0f} W/m²</td>'
                   f'<td class="num">{k["eclipse"] * 100:.1f}%</td><td class="num">{_m(k["panel"][0])} ~ {_m(k["panel"][1])}</td>'
                   f'<td class="num">{_m(k["comp"][0])} ~ {_m(k["comp"][1])}</td><td>{vio}</td></tr>')
    out.append("</tbody></table></div>")
    all_v = [(k["label"], v) for k in d["cases"] for v in k["violations"]]
    if all_v:
        bat_spec = next((k for k in c.components if k.name == "Battery"), None)
        hint = ""
        if bat_spec is not None and any(v.startswith(NODE_ZH["Battery"] + "最低") for _, v in all_v):
            hint = (f"<p>電池加熱器目前 {bat_spec.heater_power:g} W，不足以在地影期間維持 {bat_spec.T_min_C:g} °C 以上。"
                    "可以加大加熱器功率、降低電池對面板的安裝熱導，或把電池移到較暖的位置，再用冷工況重跑確認。</p>")
        out.append('<div class="finding"><b>設計上要處理的地方</b><ul>'
                   + "".join(f"<li>{e(lab)}：{e(v)}</li>" for lab, v in all_v) + "</ul>" + hint + "</div>")
    out.append("</section>")

    # ---------------------------------------------------------------- rocket
    r0 = rc.rocket
    out.append(f"""<section class="block" id="rocket"><h2>探空火箭上升段：直徑 {r0.diameter * 1000:.0f} mm、推力 {r0.thrust / 1e3:g} kN、燃燒 {r0.burn_time:g} s</h2>
<div class="spec"><span>乾重 {r0.dry_mass:g} kg</span><span>推進劑 {r0.propellant_mass:g} kg</span><span>比衝 {rk['isp']:.0f} s</span>
<span>發射仰角 {r0.launch_elevation_deg:g}°</span><span>最高點 {rk['apogee'] / 1e3:.1f} km（{rk['t_apogee']:.0f} s）</span>
<span>最大速度 {rk['vmax']:.0f} m/s</span><span>最大馬赫 {rk['mmax']:.2f}</span><span>最大動壓 {rk['qmax'] / 1e3:.0f} kPa</span></div>
<p>彈道使用美國標準大氣 1976；駐點加熱用 Fay–Riddell，錐面與箭體用 Eckert 參考溫度法（錐面邊界條件由 Taylor–Maccoll 圓錐流場求得）；
每個位置以多層 1‑D 壁面計算熱傳導。能量收支誤差 {abs(rk['imbalance']) * 100:.4f}%。</p>
<div class="grid2">
<figure><img src="figures/rocket_trajectory.png" alt="火箭高度、速度、馬赫數與動壓歷時"><figcaption>彈道：高度、速度、馬赫數與動壓。</figcaption></figure>
<figure><img src="figures/rocket_heating.png" alt="各位置氣動加熱熱通量與恢復溫度"><figcaption>各位置的氣動加熱熱通量與恢復溫度。</figcaption></figure>
<figure><img src="figures/rocket_walls.png" alt="壁面內外表面與酬載溫度"><figcaption>壁面內、外表面與酬載溫度，含燃燒結束後 {rc.post_flight_s:g} s。</figcaption></figure>
<figure><img src="figures/rocket_profile_cone.png" alt="鼻錐錐面壁厚方向溫度分布"><figcaption>鼻錐錐面（玻璃纖維 3 mm）壁厚方向溫度分布。</figcaption></figure>
</div>""")
    out.append('<div class="tbl"><table><thead><tr><th>位置</th><th>壁材</th><th>最大熱通量 kW/m²</th><th>最高恢復溫度 °C</th>'
               '<th>外壁最高 °C</th><th>內壁最高 °C</th><th>上限 °C</th><th>判定</th></tr></thead><tbody>')
    stations = {s.name: s for s in rc.stations}
    payload_row = None
    for r in rk["rows"]:
        if r["q_max_kW"] is None:
            payload_row = r
            continue
        s = stations[r["node"]]
        mat = " + ".join(f"{MAT_ZH.get(l.material, l.material)} {l.thickness * 1000:g} mm" for l in s.layers)
        out.append(f'<tr><td>{e(STATION_ZH.get(r["node"], r["node"]))}</td><td>{e(mat)}</td><td class="num">{r["q_max_kW"]:.0f}</td>'
                   f'<td class="num">{_m(r["T_r_max"], 0)}</td><td class="num">{_m(r["T_out_max"], 0)}</td><td class="num">{_m(r["T_in_max"], 0)}</td>'
                   f'<td class="num dim">{r["limit_max"]:.0f}</td><td>{_pill(r["within_limits"])}</td></tr>')
    out.append("</tbody></table></div>")
    over = [STATION_ZH.get(r["node"], r["node"]) for r in rk["rows"] if r["q_max_kW"] is not None and not r["within_limits"]]
    msg = []
    if payload_row:
        msg.append(f"酬載最高 {_m(payload_row['T_out_max'])} °C（上限 {payload_row['limit_max']:.0f} °C），"
                   f"{'在容許範圍內' if payload_row['within_limits'] else '超出容許'}。")
    if over:
        msg.append("、".join(over) + " 的外壁溫度超過材料上限。這組預設火箭沒有隔熱層，"
                   "可以在外層加軟木或矽酚醛隔熱材，範例見 examples/rocket_spaceshot_cork.json。")
    if msg:
        out.append('<div class="finding"><b>結果解讀</b>' + "".join(f"<p>{e(x)}</p>" for x in msg) + "</div>")
    out.append("</section>")

    # ---------------------------------------------------------------- flight data
    fl = d.get("flight")
    if fl:
        out.append(f"""<section class="block" id="flight"><h2>飛行實測比對：NASA 15° 圓錐（Mach 5.2）</h2>
<p>NASA TN D‑888（Rumsey &amp; Lee，1961）記錄了一枚三節火箭模型在 Wallops Island 試射時，15° 圓錐鼻錐 Inconel 蒙皮
（厚約 0.027 in）的溫度。這裡把報告中量測的 Mach 數與高度歷時直接當成輸入，讓程式計算蒙皮溫度，再和量測值比較。
原始報告只有圖，數值由掃描圖數位化取得（誤差約 ±0.1 s、±3 K）。判定準則在比對前訂定：最大誤差 ≤ 25 K、RMS ≤ 15 K。</p>
<figure><img src="figures/flight_d888.png" alt="NASA TN D-888 蒙皮溫度量測與模型比較">
<figcaption>左：蒙皮內壁溫度，圓點為量測、實線為模型（t = {fl['t0']:g} s 起，初溫 {fl['T0_C']:.1f} °C）。右：作為輸入的量測彈道。</figcaption></figure>""")
        out.append('<div class="tbl"><table><thead><tr><th>位置（距尖端）</th><th>邊界層</th><th>比對時段</th><th>平均偏差 K</th>'
                   '<th>RMS K</th><th>最大誤差 K</th><th>判定</th></tr></thead><tbody>')
        for s, st in fl["stats"].items():
            ok = st["max_abs"] <= 25.0 and st["rms"] <= 15.0
            reg = "層流" if fl["regimes"][s] == "laminar" else "紊流"
            out.append(f'<tr><td>{e(s)} in</td><td>{reg}</td><td class="num">{st["t_from"]:.1f}–{st["t_to"]:.1f} s</td>'
                       f'<td class="num">{_m(st["mean"])}</td><td class="num">{st["rms"]:.1f}</td><td class="num">{st["max_abs"]:.1f}</td>'
                       f'<td>{_pill(ok).replace("符合", "通過").replace("超出", "未通過")}</td></tr>')
        out.append("</tbody></table></div>")
        s29 = fl["stats"].get("29")
        if s29:
            out.append(f"""<div class="finding"><b>結果解讀</b>
<p>層流位置（6.5 in）全程在準則內。紊流位置（29 in）的溫度上升時間點比量測早約 {s29['lag_equiv']:.2f} s，
在 t = {s29['t_max']:.1f} s 的急升段（量測升溫率約 {s29['slope_at_max']:.0f} K/s）誤差達 {s29['max_abs']:.0f} K，超過準則；
t ≥ 19 s 之後誤差在 {s29['max_after19']:.0f} K 以內，最終溫度與量測幾乎一致。可能原因包括：模型假設從頭就是完全紊流
（實際在急升初期可能仍在轉捩）、報告使用當日探空大氣而模型使用 USSA‑1976，以及數位化的時間誤差。</p></div>""")
        out.append("</section>")

    # ---------------------------------------------------------------- MinXSS on-orbit
    mrows = d.get("minxss")
    if mrows:
        import numpy as _np
        dm = _np.array([x["d_mid"] for x in mrows])
        dp = _np.array([x["d_mid_paper"] for x in mrows])
        out.append(f"""<section class="block" id="minxss"><h2>衛星在軌實測比對：MinXSS-1（3U、ISS 軌道）</h2>
<p>MinXSS-1 是科羅拉多大學 LASP 的 3U 立方衛星，2016 年從國際太空站部署，全程對日指向。Mason 等人（2018）公布了冷工況
（β≈1°）與熱工況（β≈75°）下各子系統的在軌溫度範圍，以及他們以熱平衡試驗調參後的 Thermal Desktop 模型預測。
這裡用論文附錄的塗層、熱負載與熱導建立本程式的模型，<b>不依飛行資料調參</b>，直接比較。判定準則在比對前訂定：
溫度範圍中點差的 RMS ≤ 10 K，且至少 70% 的比較在 10 K 內。</p>
<figure><img src="figures/minxss_onorbit.png" alt="MinXSS-1 在軌溫度範圍：量測、本程式、原論文模型">
<figcaption>綠：在軌量測；藍：本程式（未調參）；紫：論文的熱平衡調參模型。數值取自論文圖 18。</figcaption></figure>""")
        out.append('<div class="tbl"><table><thead><tr><th>工況</th><th>子系統</th><th>量測 °C</th><th>本程式 °C</th>'
                   '<th>中點差 K</th><th>論文模型中點差 K</th></tr></thead><tbody>')
        for x in mrows:
            out.append(f'<tr><td>{"冷" if x["case"] == "cold" else "熱"}</td><td>{e(x["item"])}</td>'
                       f'<td class="num">{_m(x["meas"][0], 0)} ~ {_m(x["meas"][1], 0)}</td>'
                       f'<td class="num">{_m(x["model"][0])} ~ {_m(x["model"][1])}</td>'
                       f'<td class="num">{_m(x["d_mid"])}</td><td class="num dim">{_m(x["d_mid_paper"])}</td></tr>')
        out.append("</tbody></table></div>")
        out.append(f"""<div class="finding"><b>結果：未通過</b>
<p>本程式的未調參模型整體偏冷，中點差 RMS {_np.sqrt(_np.mean(dm ** 2)):.1f} K，{int(_np.sum(_np.abs(dm) <= 10))}/{len(dm)}
在 10 K 內；論文以熱平衡試驗調參後的模型為 RMS {_np.sqrt(_np.mean(dp ** 2)):.1f} K、{int(_np.sum(_np.abs(dp) <= 10))}/{len(dp)}。
差異主要來自模型簡化：每個面只有一個節點（機身太陽能板與結構板合併，實際以 Delrin 墊圈隔熱）、展開式太陽能板沒有建模、
黑色陽極處理的結構導軌（α≈0.73）與儀器開孔也沒有納入。這說明在沒有試驗數據調參時，簡化模型的絕對溫度可能差 15–20 K；
實際設計應以熱平衡試驗（或在軌遙測）配合本程式的「試驗資料比對／校準」功能修正參數。</p></div>""")
        cal = d.get("minxss_cal")
        if cal:
            hot = _np.array([x["d_mid"] for x in cal["rows"] if x["case"] == "hot"])
            cold = _np.array([x["d_mid"] for x in cal["rows"] if x["case"] == "cold"])
            p = cal["params"]
            ok = _np.sqrt(_np.mean(hot ** 2)) <= 10 and _np.mean(_np.abs(hot) <= 10) >= 0.7
            out.append(f"""<h3>校準後交叉驗證：冷工況校準 → 熱工況預測</h3>
<p>為了避免「用同一組資料調參又拿來評分」，只用冷工況校準，熱工況完全不參與，作為獨立檢驗。先做一項結構改進：
機身太陽能板改為獨立節點，以論文表 7 的 Delrin 墊圈熱導 0.2 W/K 接到結構板（這項改進是在看到上面的結果後加入的）。
再以 Nelder–Mead 校準 3 個參數（事先訂定的物理範圍）：黑色導軌面積比 {p['rail_frac']:.2f}（0–0.3）、面板間熱導
{p['G_edge']:.2f} W/K（0.1–3）、內部安裝熱導倍率 {p['G_int_mult']:.2f}（0.3–3），共 {cal['evaluations']} 次模擬。</p>
<figure><img src="figures/minxss_calibrated.png" alt="MinXSS-1 冷工況校準後、熱工況獨立檢驗">
<figcaption>藍色為校準後的本程式。左（冷工況）是訓練資料，右（熱工況）是獨立檢驗。</figcaption></figure>
<div class="tbl"><table><thead><tr><th>資料</th><th>用途</th><th>中點差 RMS K</th><th>10 K 內</th><th>判定</th></tr></thead><tbody>
<tr><td>冷工況 β≈1°</td><td>校準（訓練）</td><td class="num">{_np.sqrt(_np.mean(cold ** 2)):.1f}</td><td class="num">{int(_np.sum(_np.abs(cold) <= 10))}/5</td><td class="cat">不評分</td></tr>
<tr><td>熱工況 β≈75°</td><td>獨立檢驗</td><td class="num">{_np.sqrt(_np.mean(hot ** 2)):.1f}</td><td class="num">{int(_np.sum(_np.abs(hot) <= 10))}/5</td><td>{_pill(bool(ok)).replace("符合", "通過").replace("超出", "未通過")}</td></tr>
</tbody></table></div>
<div class="finding"><b>如何看這個結果</b><p>熱工況的獨立預測達到事先訂定的準則，進步主要來自太陽能板獨立節點（太陽能板中點差由 −42 K 降到約 0 K）。
但校準參數中導軌面積比停在上限、內部熱導倍率停在下限，冷工況的訓練誤差仍有 {_np.sqrt(_np.mean(cold ** 2)):.0f} K，
X123 電子盒仍偏冷約 15 K。這表示在合理參數範圍內，簡化模型還缺少部分熱路徑（例如儀器開孔的直射陽光、展開式太陽能板）。
要再進一步，應該增加模型節點，而不是放寬參數範圍。</p></div>""")
        out.append("</section>")

    # ---------------------------------------------------------------- validation
    out.append(f"""<section class="block" id="validation"><h2>驗證：{n_pass}/{len(vcases)} 個案例通過</h2>
<p>每個案例都把程式結果和一個獨立、可信賴的參考比較：精確解析解、官方標準表列值、文獻型錄值，或獨立的數值方法。
完整的指標、容許值與圖表在<a href="{e(vlink)}">驗證報告</a>。</p>""")
    out.append('<div class="tbl"><table><thead><tr><th>ID</th><th>案例</th><th>類別</th><th>主要指標</th><th>判定</th></tr></thead><tbody>')
    for v in vcases:
        m = v["metrics"][0]
        out.append(f'<tr><td class="num"><a href="{e(vlink)}#{e(v["id"].lower())}">{e(v["id"])}</a></td><td>{e(v["title"])}</td>'
                   f'<td class="cat">{e(v["category"])}</td><td class="num">{e(m["name"])}: {m["value"]:.3g} {e(m["unit"])}</td>'
                   f'<td><span class="v {"pass" if v["passed"] else "fail"}">{"通過" if v["passed"] else "未通過"}</span></td></tr>')
    out.append("</tbody></table></div>")
    twin_txt = (f"雙生試驗示範：從合成資料找回已知參數（G_edge {twin['recovered']['G_edge']:.3f}，真值 {twin['truth']['G_edge']:.3f}；"
                f"校準後 RMS {twin['rms_calibrated']:.2f} K）。這份資料由程式產生，只證明校準流程可用。") if twin else ""
    out.append(f"""<div class="note"><b>如何解讀</b>
<p>A–D 類案例證明求解器與各物理模組算得正確；M 類案例用公開的實測資料檢驗整體模型：火箭氣動加熱（NASA TN D‑888）
層流位置通過、紊流急升段未通過；立方衛星（MinXSS-1）在未調參的情況下偏冷、未通過。你的衛星的塗層、接觸熱導與功耗
需要用熱真空熱平衡試驗或在軌遙測確認，程式已內建比對與自動校準流程（GUI「試驗資料比對」頁，或
<code>python -m thermal_sim correlate</code>）。</p>
<p>{e(twin_txt)}</p></div></section>""")

    # ---------------------------------------------------------------- run it
    clone = f"git clone {repo_url.rstrip('/')}.git" if repo_url else "git clone <repository-url>"
    out.append(f"""<section class="block" id="run"><h2>自己執行</h2>
<p>需要 Python 3.10 以上，只依賴 numpy、matplotlib 與 pillow。</p>
<pre>{e(clone)}
cd cube-thermal
pip install -r requirements.txt
python run_gui.py                                  # 圖形介面
python -m thermal_sim validate --out validation_report   # 重跑全部驗證案例
python -m thermal_sim showcase --out docs          # 重新產生這一頁</pre>
</section>""")
    out.append(f'<footer>產生時間 {e(d["generated"])} · thermal_sim v{e(d["version"])} · 以 <code>python -m thermal_sim showcase</code> 重現</footer></div>')
    frag = "\n".join(out)
    return standalone(frag) if standalone_doc else frag


def write_showcase(out_dir="docs", validation_dir="validation_report", repo_url=None, site_url=None, gif=True,
                   progress=print):
    d = run_showcase(out_dir, validation_dir, gif=gif, progress=progress)
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_showcase_html(d, repo_url, site_url, standalone_doc=True))
    open(os.path.join(out_dir, ".nojekyll"), "w").close()
    return path, d
