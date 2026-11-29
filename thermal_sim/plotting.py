"""Presentation-quality figures (matplotlib) for CubeSat, rocket and validation results."""
from __future__ import annotations

import math

import matplotlib
import matplotlib.font_manager
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .constants import KELVIN, R_EARTH

# DejaVu Sans first (math symbols, minus sign, Greek); CJK glyphs fall back to the next fonts
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Microsoft JhengHei", "Microsoft YaHei", "Noto Sans CJK TC",
                                          "PingFang TC", "Heiti TC", "Arial Unicode MS"]
_avail = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
matplotlib.rcParams["font.family"] = [f for f in matplotlib.rcParams["font.sans-serif"] if f in _avail] or ["sans-serif"]
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 100
matplotlib.rcParams["savefig.dpi"] = 200
matplotlib.rcParams["axes.grid"] = True
matplotlib.rcParams["grid.alpha"] = 0.3
matplotlib.rcParams["axes.spines.top"] = False
matplotlib.rcParams["axes.spines.right"] = False

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf",
           "#bcbd22", "#7f7f7f"]
FACE_LABEL = {"+X": "+X", "-X": "-X", "+Y": "+Y", "-Y": "-Y", "+Z": "+Z", "-Z": "-Z"}


def new_figure(w=9.0, h=5.0):
    return Figure(figsize=(w, h), layout="constrained")


def _shade_eclipse(ax, t, ecl, period, t0, t1, scale=1.0):
    """Shade eclipse intervals on a time axis (t in s, plotted as t*scale)."""
    n_orb = int(math.ceil((t1 - t0) / period)) + 1
    tt = np.asarray(t)
    e = np.asarray(ecl, bool)
    if not e.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, e.astype(int), 0]))
    k0 = int(math.floor(t0 / period))
    for k in range(k0, k0 + n_orb):
        for a, b in zip(edges[::2], edges[1::2]):
            ta = k * period + tt[a]
            tb = k * period + (tt[b] if b < len(tt) else period)
            if tb < t0 or ta > t1:
                continue
            ax.axvspan(max(ta, t0) * scale, min(tb, t1) * scale, color="0.2", alpha=0.10, lw=0)


# ============================================================================ CubeSat
def fig_cubesat_temperatures(res, last_orbits=2, nodes=None, fig=None):
    fig = fig or new_figure()
    ax = fig.add_subplot(111)
    tr = res.transient
    P = res.period
    t0 = max(0.0, tr.t[-1] - last_orbits * P)
    m = tr.t >= t0 - 1e-9
    nodes = nodes or [n for n in tr.names if n != "SPACE"]
    for k, n in enumerate(nodes):
        ls = "-" if n in FACE_LABEL else "--"
        lw = 1.3 if n in FACE_LABEL else 2.2
        ax.plot(tr.t[m] / 60, tr.T_C(n)[m], ls, lw=lw, color=PALETTE[k % len(PALETTE)], label=n)
    _shade_eclipse(ax, res.fluxes["t"], res.fluxes["eclipse"], P, t0, tr.t[-1], 1 / 60)
    ax.set_xlabel("時間 Time [min]")
    ax.set_ylabel("溫度 Temperature [°C]")
    c = res.config
    ax.set_title(f"{c.name}: h={c.altitude_km:.0f} km, β={c.beta_deg:.0f}°, 姿態={c.attitude}, 環境={c.env_case}（灰底=地影）")
    ax.legend(ncol=3, fontsize=8, loc="best")
    return fig


def fig_cubesat_fluxes(res, fig=None):
    fig = fig or new_figure(10, 6)
    fl = res.fluxes
    from .viewfactors import FACE_NAMES
    axs = fig.subplots(2, 3, sharex=True, sharey=True)
    th = np.degrees(fl["theta"])
    A = res.face_props["area"]
    al = res.face_props["alpha"]
    ep = res.face_props["eps"]
    for k, ax in enumerate(axs.flat):
        s = al[k] * fl["solar"][:, k]
        a = al[k] * fl["albedo"][:, k]
        i = ep[k] * fl["ir"][:, k]
        ax.stackplot(th, s, a, i, colors=["#ffbf00", "#6baed6", "#e6550d"], alpha=0.85,
                     labels=["太陽 Solar", "反照 Albedo", "地球紅外 IR"])
        ax.set_title(f"面 {FACE_NAMES[k]}  (A={A[k] * 1e4:.0f} cm², α={al[k]:.2f}, ε={ep[k]:.2f})", fontsize=9)
        ecl = fl["eclipse"]
        if ecl.any():
            ax.fill_between(th, 0, 1, where=ecl, transform=ax.get_xaxis_transform(), color="0.2", alpha=0.1, lw=0)
    for ax in axs[-1]:
        ax.set_xlabel("軌道角 Orbit angle from noon [°]")
    for ax in axs[:, 0]:
        ax.set_ylabel("吸收熱通量 [W/m²]")
    axs[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("各面吸收之軌道熱通量 Absorbed orbital heat flux per face")
    return fig


def fig_orbit_3d(res, fig=None):
    fig = fig or new_figure(7, 6)
    ax = fig.add_subplot(111, projection="3d")
    R = R_EARTH / 1e3
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(R * np.cos(u) * np.sin(v), R * np.sin(u) * np.sin(v), R * np.cos(v),
                    color="#4a90d9", alpha=0.35, lw=0)
    pos = res.fluxes["positions"] / 1e3
    ecl = res.fluxes["eclipse"]
    ax.scatter(*pos[~ecl].T, s=4, c="#ffb000", label="日照 Sunlit")
    ax.scatter(*pos[ecl].T, s=4, c="#222222", label="地影 Eclipse")
    s = res.fluxes["sun"] * R * 1.8
    ax.quiver(0, 0, 0, *s, color="#ff8c00", lw=2, arrow_length_ratio=0.1)
    ax.text(*(s * 1.05), "Sun", color="#ff8c00")
    ax.set_box_aspect((1, 1, 1))
    lim = (R + res.config.altitude_km) * 1.1
    for f in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        f(-lim, lim)
    ax.set_xlabel("x [km]")
    ax.set_ylabel("y [km]")
    ax.set_zlabel("z (軌道法向) [km]")
    ef = ecl.mean()
    ax.set_title(f"軌道幾何  β={res.config.beta_deg:.0f}°, 週期 {res.period / 60:.1f} min, 地影比 {ef * 100:.1f}%")
    ax.legend(loc="upper left", fontsize=8)
    return fig


def _box_faces(L):
    Lx, Ly, Lz = np.asarray(L) / 2
    c = np.array([[x, y, z] for x in (-Lx, Lx) for y in (-Ly, Ly) for z in (-Lz, Lz)])
    idx = {"+X": [4, 5, 7, 6], "-X": [0, 1, 3, 2], "+Y": [2, 3, 7, 6], "-Y": [0, 1, 5, 4],
           "+Z": [1, 3, 7, 5], "-Z": [0, 2, 6, 4]}
    return {k: c[v] for k, v in idx.items()}


def fig_cubesat_3d(res, time_index=-1, fig=None, vmin=None, vmax=None):
    """3-D box coloured by panel temperature at a given saved time index."""
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    from .viewfactors import FACE_NAMES
    fig = fig or new_figure(8, 5.5)
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1.25])
    ax = fig.add_subplot(gs[0], projection="3d")
    tab = fig.add_subplot(gs[1])
    tab.axis("off")
    tr = res.transient
    lo = res.last_orbit()
    Tall = np.concatenate([lo.T_C(f) for f in FACE_NAMES])
    vmin = np.floor(Tall.min()) if vmin is None else vmin
    vmax = np.ceil(Tall.max()) if vmax is None else vmax
    norm = mcolors.Normalize(vmin, vmax)
    cmap = matplotlib.colormaps["coolwarm"]
    dims = np.asarray(res.face_props["dims"], float)
    faces = _box_faces(dims)
    normals = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "-Y": [0, -1, 0], "+Z": [0, 0, 1], "-Z": [0, 0, -1]}
    lines = []
    elev, azim = 22.0, -58.0
    view = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)),
                     np.cos(np.radians(elev)) * np.sin(np.radians(azim)), np.sin(np.radians(elev))])
    for f in FACE_NAMES:
        T = tr.T_C(f)[time_index]
        ax.add_collection3d(Poly3DCollection([faces[f]], facecolor=cmap(norm(T)), edgecolor="k", lw=0.8, alpha=0.92))
        n = np.array(normals[f], float)
        p = n * (dims / 2 + 0.22 * dims.max())
        if n @ view > 0:
            ax.text(*p, f, fontsize=9, ha="center", va="center", weight="bold", zorder=50,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
        else:
            ax.text(*p, f"({f})", fontsize=7, ha="center", va="center", color="0.55")
        lines.append((f, T))
    m = dims.max() * 0.75
    for fset in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        fset(-m, m)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    # body axes triad
    o = -m * np.array([0.95, 0.95, 0.95])
    for k, (c, lab) in enumerate((("#d62728", "X"), ("#2ca02c", "Y"), ("#1f77b4", "Z"))):
        v = np.zeros(3); v[k] = 0.35 * m
        ax.quiver(*o, *v, color=c, lw=1.5, arrow_length_ratio=0.25)
        ax.text(*(o + 1.25 * v), lab, color=c, fontsize=8)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=tab, location="left", shrink=0.55, label="面板溫度 [°C]", pad=0.0)
    from matplotlib.patches import Rectangle
    y = 0.98
    tab.text(0.40, y, "溫度 [°C]", fontsize=10, weight="bold", transform=tab.transAxes, va="top")
    for f, T in lines:
        y -= 0.07
        tab.add_patch(Rectangle((0.40, y - 0.045), 0.07, 0.04, transform=tab.transAxes, color=cmap(norm(T)), ec="k", lw=0.5))
        tab.text(0.50, y - 0.025, f, fontsize=9, transform=tab.transAxes, va="center")
        tab.text(1.0, y - 0.025, f"{T:6.1f}", fontsize=9, ha="right", family="monospace", transform=tab.transAxes, va="center")
    y -= 0.03
    for c in res.config.components:
        y -= 0.07
        Tc = tr.T_C(c.name)[time_index]
        nm = c.name if len(c.name) <= 11 else c.name[:10] + "…"
        tab.text(0.40, y, nm, fontsize=8, transform=tab.transAxes, va="top")
        tab.text(1.0, y, f"{Tc:6.1f}", fontsize=9, ha="right", family="monospace", transform=tab.transAxes, va="top")
    t = tr.t[time_index]
    phase = (t % res.period) / res.period * 360
    ecl = np.interp(t % res.period, res.fluxes["t"], res.fluxes["eclipse"].astype(float)) > 0.5
    fig.suptitle(f"機體面板溫度  t={t / 60:.1f} min，軌道角 {phase:.0f}°（{'地影中' if ecl else '日照'}）")
    return fig


def fig_cubesat_limits(res, fig=None):
    rows = [r for r in res.summary_table()]
    fig = fig or new_figure(9, 0.45 * len(rows) + 1.5)
    ax = fig.add_subplot(111)
    y = np.arange(len(rows))
    for k, r in enumerate(rows):
        ok = r["within_limits"]
        col = "#2ca02c" if ok else ("#d62728" if ok is False else "#1f77b4")
        ax.barh(k, r["max"] - r["min"], left=r["min"], color=col, alpha=0.8, height=0.55)
        ax.plot([r["mean"]], [k], "k|", ms=12)
        if r["limit_min"] is not None:
            ax.plot([r["limit_min"], r["limit_max"]], [k, k], color="0.3", lw=0.8, ls=":")
            for xl in (r["limit_min"], r["limit_max"]):
                ax.plot([xl, xl], [k - 0.32, k + 0.32], color="0.25", lw=2)
        ax.text(r["max"] + 0.8, k, f"{r['min']:.1f} ~ {r['max']:.1f} °C", va="center", fontsize=8)
    ax.set_yticks(y, [r["node"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("溫度 [°C]（最後一圈軌道）")
    ax.set_title("溫度範圍 vs. 容許範圍（綠=符合、紅=超出、黑色端線=容許上下限）")
    return fig


ENV_COLOR = {"cold": "#1f77b4", "nominal": "#7f7f7f", "hot": "#d62728"}


def fig_case_envelope(results, fig=None):
    """Last-orbit temperature range of every node for several cases, e.g. {"cold": r1, "nominal": r2, "hot": r3}.

    One horizontal bar per case and node; black end-lines mark the component's allowable limits.
    """
    labels = list(results)
    tables = {k: {r["node"]: r for r in results[k].summary_table()} for k in labels}
    nodes = [r["node"] for r in results[labels[0]].summary_table()]
    n = len(labels)
    h = 0.8 / n
    fig = fig or new_figure(9, 0.62 * len(nodes) + 1.6)
    ax = fig.add_subplot(111)
    for i, node in enumerate(nodes):
        for j, k in enumerate(labels):
            r = tables[k][node]
            col = ENV_COLOR.get(results[k].config.env_case, PALETTE[j % len(PALETTE)])
            ax.barh(i - 0.4 + h * (j + 0.5), r["max"] - r["min"], left=r["min"], height=h * 0.85,
                    color=col, alpha=0.85, label=k if i == 0 else None)
        r = tables[labels[0]][node]
        if r["limit_min"] is not None:
            for xl in (r["limit_min"], r["limit_max"]):
                ax.plot([xl, xl], [i - 0.45, i + 0.45], color="0.15", lw=2)
    ax.set_yticks(range(len(nodes)), nodes)
    ax.invert_yaxis()
    ax.set_xlabel("溫度 [°C]（各工況最後一圈軌道）")
    ax.set_title("冷／標稱／熱工況溫度包絡（黑色端線＝元件容許上下限）")
    ax.margins(x=0.03)
    fig.legend(loc="outside lower center", ncol=n, fontsize=9, frameon=False)
    return fig


def fig_beta_history(days, betas, fig=None, title=""):
    fig = fig or new_figure(9, 4)
    ax = fig.add_subplot(111)
    ax.plot(days, np.degrees(betas), color=PALETTE[0])
    ax.set_xlabel("天數 Days from start")
    ax.set_ylabel("β 角 [°]")
    ax.set_title(title or "β 角隨時間變化（含 J2 升交點進動）")
    return fig


# ============================================================================ Rocket
def fig_trajectory(traj, fig=None):
    fig = fig or new_figure(10, 6)
    axs = fig.subplots(2, 2, sharex=True)
    t = traj.t
    axs[0, 0].plot(t, traj.z / 1e3, color=PALETTE[0])
    axs[0, 0].set_ylabel("高度 Altitude [km]")
    axs[0, 1].plot(t, traj.V, color=PALETTE[1])
    axs[0, 1].set_ylabel("速度 Velocity [m/s]")
    axs[1, 0].plot(t, traj.mach, color=PALETTE[2])
    axs[1, 0].set_ylabel("馬赫數 Mach")
    axs[1, 1].plot(t, traj.qdyn / 1e3, color=PALETTE[3])
    axs[1, 1].set_ylabel("動壓 q [kPa]")
    for ax in axs[-1]:
        ax.set_xlabel("時間 [s]")
    fig.suptitle(f"火箭彈道：遠地點 {traj.apogee / 1e3:.1f} km, 最大馬赫 {traj.mach.max():.2f}, 最大動壓 {traj.qdyn.max() / 1e3:.0f} kPa")
    return fig


def fig_rocket_heating(res, fig=None):
    fig = fig or new_figure(10, 6)
    axs = fig.subplots(2, 1, sharex=True)
    t = res.transient.t
    for k, st in enumerate(res.config.stations):
        hh = res.heat_history[st.name]
        axs[0].plot(t, hh["q"] / 1e3, color=PALETTE[k], label=st.name)
        axs[1].plot(t, hh["T_r"] - KELVIN, color=PALETTE[k], ls="--", lw=1)
        axs[1].plot(t, res.transient.T_C(res.station_nodes[st.name]["out"]), color=PALETTE[k], lw=2)
    axs[0].set_ylabel("氣動加熱熱通量 q [kW/m²]")
    axs[0].legend(fontsize=8)
    axs[1].set_ylabel("溫度 [°C]")
    axs[1].set_xlabel("時間 [s]")
    axs[1].set_title("實線 = 外表面溫度；虛線 = 恢復溫度 T_r（stagnation: T₀）", fontsize=9)
    fig.suptitle("氣動加熱與外表面溫度 Aerodynamic heating & outer wall temperature")
    return fig


def fig_rocket_wall_temps(res, fig=None):
    fig = fig or new_figure(10, 5)
    ax = fig.add_subplot(111)
    t = res.transient.t
    for k, st in enumerate(res.config.stations):
        sn = res.station_nodes[st.name]
        ax.plot(t, res.transient.T_C(sn["out"]), color=PALETTE[k], lw=2, label=f"{st.name} 外")
        ax.plot(t, res.transient.T_C(sn["in"]), color=PALETTE[k], lw=1.2, ls="--", label=f"{st.name} 內")
    p = res.config.payload
    ax.plot(t, res.transient.T_C(p.name), color="k", lw=2.5, label=p.name)
    ax.axvline(res.config.rocket.burn_time, color="0.5", ls=":", lw=1)
    ax.text(res.config.rocket.burn_time, ax.get_ylim()[1], " 熄火", va="top", fontsize=8, color="0.4")
    ax.axvline(res.trajectory.t[-1], color="0.5", ls=":", lw=1)
    ax.text(res.trajectory.t[-1], ax.get_ylim()[1], " 彈道結束", va="top", fontsize=8, color="0.4")
    ax.set_xlabel("時間 [s]")
    ax.set_ylabel("溫度 [°C]")
    ax.set_title("壁面內/外表面與酬載溫度")
    ax.legend(ncol=2, fontsize=8)
    return fig


def fig_rocket_wall_profile(res, station_index=1, fig=None):
    fig = fig or new_figure(9, 5)
    ax = fig.add_subplot(111)
    st = res.config.stations[station_index]
    sn = res.station_nodes[st.name]
    tr = res.transient
    T = np.column_stack([tr.T_C(c) for c in sn["cells"]])
    x = sn["x"] * 1e3
    im = ax.pcolormesh(tr.t, x, T.T, shading="auto", cmap="inferno")
    ax.invert_yaxis()
    fig.colorbar(im, ax=ax, label="溫度 [°C]")
    ax.set_xlabel("時間 [s]")
    ax.set_ylabel("距外表面深度 [mm]")
    ax.set_title(f"{st.name}：壁厚方向溫度分布")
    return fig


# ============================================================================ correlation
def fig_correlation(comp, fig=None):
    fig = fig or new_figure(10, 6)
    axs = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1.4])
    for k, (sensor, d) in enumerate(comp["sensors"].items()):
        c = PALETTE[k % len(PALETTE)]
        axs[0].plot(d["t"] / 60, d["T_test"], "o", ms=3, color=c, alpha=0.6, label=f"{sensor} 量測")
        axs[0].plot(d["t"] / 60, d["T_model"], "-", lw=1.8, color=c, label=f"{sensor} 模型")
        axs[1].plot(d["t"] / 60, d["T_model"] - d["T_test"], "-", lw=1.2, color=c)
    crit = comp["criteria"]
    axs[1].axhspan(-crit["mean"], crit["mean"], color="#2ca02c", alpha=0.08)
    axs[0].set_ylabel("溫度 [°C]")
    axs[1].set_ylabel("ΔT 模型-量測 [K]")
    axs[1].set_xlabel("時間 [min]")
    axs[0].legend(ncol=2, fontsize=7)
    o = comp["overall"]
    verdict = "通過" if o["passed"] else "未通過"
    axs[0].set_title(f"模型-試驗相關性：平均ΔT={o['mean']:+.2f} K, σ={o['std']:.2f} K, 最大|ΔT|={o['max_abs']:.2f} K → {verdict}"
                     f"（準則 |平均|≤{crit['mean']} K, σ≤{crit['std']} K）")
    return fig


def export_cubesat_gif(res, path, n_frames=36, fps=8):
    """Animated GIF of the 3-D panel temperatures over the last orbit."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image
    from .viewfactors import FACE_NAMES
    tr = res.transient
    i0 = int(np.searchsorted(tr.t, tr.t[-1] - res.period))
    idx = np.linspace(i0, len(tr.t) - 1, n_frames).astype(int)
    lo = res.last_orbit()
    Tall = np.concatenate([lo.T_C(f) for f in FACE_NAMES])
    vmin, vmax = np.floor(Tall.min()), np.ceil(Tall.max())
    frames = []
    for k in idx:
        fig = fig_cubesat_3d(res, int(k), vmin=vmin, vmax=vmax)
        cv = FigureCanvasAgg(fig)
        cv.draw()
        w, h = cv.get_width_height()
        img = Image.frombuffer("RGBA", (w, h), bytes(cv.buffer_rgba()), "raw", "RGBA", 0, 1).convert("RGB")
        frames.append(img.convert("P", palette=Image.ADAPTIVE))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    return path
