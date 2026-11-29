"""Tkinter desktop GUI: 立方衛星 / 火箭 熱平衡模擬器.

Run:  python -m thermal_sim gui      (or python run_gui.py)
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import queue
import threading
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from . import plotting as P
from .constants import KELVIN
from .cubesat import CUBESAT_SIZES, ComponentSpec, CubeSatConfig, FaceSpec, simulate_cubesat
from .materials import COATINGS, MATERIALS
from .rocket import PayloadSpec, RocketThermalConfig, WallStation, simulate_rocket
from .trajectory import RocketConfig
from .viewfactors import FACE_NAMES
from .wall import Layer

APP_TITLE = "Cube Thermal — 立方衛星／火箭 熱平衡模擬器"


# ============================================================================ widgets
class EditableTree(ttk.Frame):
    """Treeview whose cells can be edited by double-click."""

    def __init__(self, master, columns, headings, widths, choices=None, height=5, defaults=None):
        super().__init__(master)
        self.columns = columns
        self.choices = choices or {}
        self.defaults = defaults or [""] * len(columns)
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=height)
        for c, h, w in zip(columns, headings, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="center", stretch=False)
        xs = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(xscrollcommand=xs.set)
        self.tree.grid(row=0, column=0, columnspan=3, sticky="nsew")
        xs.grid(row=1, column=0, columnspan=3, sticky="ew")
        ttk.Button(self, text="＋ 新增列", command=self.add_row).grid(row=2, column=0, sticky="w")
        ttk.Button(self, text="－ 刪除選取", command=self.del_row).grid(row=2, column=1, sticky="w")
        ttk.Label(self, text="（雙擊儲存格編輯）", foreground="gray").grid(row=2, column=2, sticky="e")
        self.columnconfigure(2, weight=1)
        self.tree.bind("<Double-1>", self._edit)

    def _edit(self, ev):
        row = self.tree.identify_row(ev.y)
        col = self.tree.identify_column(ev.x)
        if not row or not col:
            return
        ci = int(col[1:]) - 1
        cname = self.columns[ci]
        bbox = self.tree.bbox(row, col)
        if not bbox:
            return
        x, y, w, h = bbox
        val = self.tree.set(row, cname)
        if cname in self.choices:
            e = ttk.Combobox(self.tree, values=self.choices[cname], state="readonly")
            e.set(val)
        else:
            e = ttk.Entry(self.tree)
            e.insert(0, val)
            e.select_range(0, "end")
        e.place(x=x, y=y, width=max(w, 80), height=h)
        e.focus_set()

        def done(_=None):
            if e.winfo_exists():
                self.tree.set(row, cname, e.get())
                e.destroy()

        e.bind("<Return>", done)
        e.bind("<FocusOut>", done)
        e.bind("<Escape>", lambda _: e.destroy())
        if isinstance(e, ttk.Combobox):
            e.bind("<<ComboboxSelected>>", done)

    def add_row(self, values=None):
        self.tree.insert("", "end", values=values or self.defaults)

    def del_row(self):
        for i in self.tree.selection():
            self.tree.delete(i)

    def rows(self):
        return [[self.tree.set(i, c) for c in self.columns] for i in self.tree.get_children()]

    def set_rows(self, rows):
        self.tree.delete(*self.tree.get_children())
        for r in rows:
            self.tree.insert("", "end", values=r)


class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=430):
        super().__init__(master)
        self.canvas = tk.Canvas(self, width=width, highlightthickness=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


class Form:
    """Grid of labelled entries / comboboxes bound to StringVars."""

    def __init__(self, master, title):
        self.frame = ttk.LabelFrame(master, text=title, padding=6)
        self.frame.pack(fill="x", padx=4, pady=4)
        self.vars = {}
        self.r = 0

    def entry(self, key, label, value, width=12, tip=""):
        ttk.Label(self.frame, text=label).grid(row=self.r, column=0, sticky="w", pady=1)
        v = tk.StringVar(value=str(value))
        ttk.Entry(self.frame, textvariable=v, width=width).grid(row=self.r, column=1, sticky="w")
        if tip:
            ttk.Label(self.frame, text=tip, foreground="gray").grid(row=self.r, column=2, sticky="w", padx=4)
        self.vars[key] = v
        self.r += 1
        return v

    def combo(self, key, label, values, value, width=22, tip=""):
        ttk.Label(self.frame, text=label).grid(row=self.r, column=0, sticky="w", pady=1)
        v = tk.StringVar(value=str(value))
        ttk.Combobox(self.frame, textvariable=v, values=values, width=width, state="readonly").grid(
            row=self.r, column=1, columnspan=2, sticky="w")
        if tip:
            ttk.Label(self.frame, text=tip, foreground="gray").grid(row=self.r, column=3, sticky="w", padx=4)
        self.vars[key] = v
        self.r += 1
        return v

    def check(self, key, label, value):
        v = tk.BooleanVar(value=value)
        ttk.Checkbutton(self.frame, text=label, variable=v).grid(row=self.r, column=0, columnspan=2, sticky="w")
        self.vars[key] = v
        self.r += 1
        return v

    def get(self, key, typ=float):
        s = self.vars[key].get()
        if typ is bool:
            return bool(s)
        if typ is str:
            return s
        s = str(s).strip()
        if s == "":
            return None
        return typ(s)


class PlotPanel(ttk.Frame):
    """Right-hand plot area with a figure selector, toolbar and export buttons."""

    def __init__(self, master, choices, on_select, extra_buttons=()):
        super().__init__(master)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="圖表：").pack(side="left")
        self.sel = tk.StringVar(value=choices[0])
        cb = ttk.Combobox(bar, textvariable=self.sel, values=choices, state="readonly", width=28)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: on_select(self.sel.get()))
        ttk.Button(bar, text="匯出圖檔 PNG", command=self.save_png).pack(side="left", padx=4)
        for text, cmd in extra_buttons:
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=2)
        self.holder = ttk.Frame(self)
        self.holder.pack(fill="both", expand=True)
        self.bottom = ttk.Frame(self)
        self.bottom.pack(fill="x")
        self.canvas = None
        self.toolbar = None
        self.fig = None

    def show(self, fig):
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.toolbar.destroy()
        self.fig = fig
        self.canvas = FigureCanvasTkAgg(fig, master=self.holder)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.holder, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw()

    def save_png(self):
        if self.fig is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if p:
            self.fig.savefig(p, dpi=200)


def run_async(root, status_var, fn, on_done, label="計算中…"):
    """Run fn() in a worker thread; deliver its result to on_done on the Tk main thread."""
    q = queue.Queue()
    status_var.set(label)

    def work():
        try:
            q.put(("ok", fn()))
        except Exception as ex:  # noqa
            q.put(("err", traceback.format_exc()))

    threading.Thread(target=work, daemon=True).start()

    def poll():
        try:
            kind, val = q.get_nowait()
        except queue.Empty:
            root.after(100, poll)
            return
        if kind == "ok":
            status_var.set("完成")
            on_done(val)
        else:
            status_var.set("錯誤")
            messagebox.showerror("計算錯誤", val[-2000:])

    root.after(100, poll)


# ============================================================================ CubeSat tab
class CubeSatTab(ttk.Frame):
    PLOTS = ["溫度歷時（最後 2 圈）", "各面吸收熱通量", "軌道幾何 3D", "機體面板溫度 3D", "溫度範圍 vs 容許值", "β 角年變化"]

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.result = None
        self.beta_data = None
        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left = ScrollFrame(pw, width=470)
        pw.add(left, weight=0)
        right = ttk.Frame(pw)
        pw.add(right, weight=1)
        L = left.inner
        bar = ttk.Frame(L)
        bar.pack(fill="x", pady=4)
        ttk.Button(bar, text="▶ 執行模擬", command=self.run).pack(side="left", padx=2)
        ttk.Button(bar, text="載入設定", command=self.load).pack(side="left", padx=2)
        ttk.Button(bar, text="儲存設定", command=self.save).pack(side="left", padx=2)
        ttk.Button(bar, text="匯出 CSV", command=self.export_csv).pack(side="left", padx=2)

        c = CubeSatConfig()
        f = self.f_geo = Form(L, "幾何與結構")
        f.entry("name", "名稱", c.name, 20)
        f.combo("size", "尺寸", list(CUBESAT_SIZES), c.size, 8)
        f.combo("long_axis", "長軸方向（機體軸）", ["X", "Y", "Z"], c.long_axis, 4)
        f.combo("panel_material", "面板材料", list(MATERIALS), c.panel_material)
        f.entry("panel_thickness", "面板厚度 [mm]", c.panel_thickness * 1e3)
        f.entry("panel_extra_areal_mass", "面板附加面密度 [kg/m²]", c.panel_extra_areal_mass, tip="PCB/電池片/膠")
        f.entry("G_edge", "相鄰面板導熱 G [W/K]", c.G_edge, tip="每條邊")
        f.entry("eps_internal", "面板內側發射率 ε", c.eps_internal)
        f.entry("cell_efficiency", "太陽電池效率 η", c.cell_efficiency)

        ff = ttk.LabelFrame(L, text="外表面塗層 / 太陽電池覆蓋率", padding=6)
        ff.pack(fill="x", padx=4, pady=4)
        self.face_vars = {}
        ttk.Label(ff, text="面").grid(row=0, column=0)
        ttk.Label(ff, text="塗層（α / ε）").grid(row=0, column=1)
        ttk.Label(ff, text="電池覆蓋率").grid(row=0, column=2)
        names = [f"{k}  ({v.alpha:.2f}/{v.eps:.2f})" for k, v in COATINGS.items()]
        self._coat_lookup = {n: k for n, k in zip(names, COATINGS)}
        self._coat_rev = {k: n for n, k in self._coat_lookup.items()}
        for k, fn in enumerate(FACE_NAMES):
            ttk.Label(ff, text=fn).grid(row=k + 1, column=0)
            v1 = tk.StringVar(value=self._coat_rev[c.faces[fn].coating])
            ttk.Combobox(ff, textvariable=v1, values=names, width=36, state="readonly").grid(row=k + 1, column=1)
            v2 = tk.StringVar(value=str(c.faces[fn].solar_cell_fraction))
            ttk.Entry(ff, textvariable=v2, width=6).grid(row=k + 1, column=2)
            self.face_vars[fn] = (v1, v2)

        ttk.Label(L, text="內部元件（質量 kg、比熱 J/kgK、功耗 W、安裝導熱 W/K、輻射面積 m²、加熱器）").pack(anchor="w", padx=6)
        cols = ["name", "mass", "cp", "power", "G_mount", "area", "emissivity", "heater_power", "heater_on_C",
                "heater_off_C", "T_min_C", "T_max_C"]
        heads = ["名稱", "質量", "比熱", "功耗", "G安裝", "面積", "ε", "加熱器W", "開°C", "關°C", "下限°C", "上限°C"]
        self.comp = EditableTree(L, cols, heads, [120, 50, 50, 50, 55, 50, 40, 60, 45, 45, 55, 55],
                                 defaults=["新元件", 0.2, 900, 0.5, 0.1, 0.01, 0.85, 0, 0, 5, -20, 60])
        self.comp.pack(fill="x", padx=4)
        self.comp.set_rows([[getattr(cc, k) for k in cols] for cc in c.components])

        f = self.f_orb = Form(L, "軌道與環境")
        f.entry("altitude_km", "軌道高度 [km]", c.altitude_km)
        f.entry("beta_deg", "β 角 [°]", c.beta_deg, tip="太陽與軌道面夾角")
        f.combo("attitude", "姿態", ["nadir", "sun", "inertial", "tumble"], c.attitude, 10,
                tip="nadir=對地, sun=對日, tumble=翻滾")
        f.combo("env_case", "環境工況", ["cold", "nominal", "hot"], c.env_case, 10)
        f.entry("solar_flux", "太陽常數覆寫 [W/m²]", "", tip="空白=依工況")
        f.entry("albedo", "反照率覆寫", "")
        f.entry("earth_ir", "地球紅外覆寫 [W/m²]", "")
        f = self.f_beta = Form(L, "β 角年變化（J2 進動）")
        f.entry("incl", "傾角 [°]（空白=太陽同步）", "")
        f.entry("raan", "初始升交點赤經 RAAN [°]", 0.0)
        f.entry("date", "起始日期 YYYY-MM-DD", dt.date.today().isoformat())
        ttk.Button(f.frame, text="計算 β 角 365 天", command=self.beta_calc).grid(row=f.r, column=0, columnspan=2, sticky="w")
        f.r += 1
        f = self.f_sim = Form(L, "數值設定")
        f.entry("n_orbits", "模擬圈數", c.n_orbits)
        f.entry("dt", "時間步長 [s]", c.dt)
        f.combo("method", "積分法", ["bdf2", "euler"], c.method, 8)

        self.plot = PlotPanel(right, self.PLOTS, self.show_plot, [("匯出 3D 動畫 GIF", self.export_gif)])
        self.plot.pack(fill="both", expand=True)
        self.slider = tk.Scale(self.plot.bottom, from_=0, to=100, orient="horizontal", label="時間（最後一圈 %）",
                               command=lambda v: self._update_3d())
        self.summary = tk.Text(right, height=9, font=("Consolas", 9))
        self.summary.pack(fill="x")

    # ---------------------------------------------------------------- config
    def config(self) -> CubeSatConfig:
        g, o, s = self.f_geo, self.f_orb, self.f_sim
        faces = {fn: FaceSpec(self._coat_lookup[v1.get()], float(v2.get())) for fn, (v1, v2) in self.face_vars.items()}
        comps = []
        cols = self.comp.columns
        for r in self.comp.rows():
            kw = {k: float(v) for k, v in zip(cols[1:], r[1:])}
            comps.append(ComponentSpec(r[0], **kw))
        return CubeSatConfig(
            name=g.get("name", str), size=g.get("size", str), long_axis=g.get("long_axis", str),
            panel_material=g.get("panel_material", str), panel_thickness=g.get("panel_thickness") / 1e3,
            panel_extra_areal_mass=g.get("panel_extra_areal_mass"), G_edge=g.get("G_edge"),
            eps_internal=g.get("eps_internal"), cell_efficiency=g.get("cell_efficiency"), faces=faces,
            components=comps, altitude_km=o.get("altitude_km"), beta_deg=o.get("beta_deg"),
            attitude=o.get("attitude", str), env_case=o.get("env_case", str), solar_flux=o.get("solar_flux"),
            albedo=o.get("albedo"), earth_ir=o.get("earth_ir"), n_orbits=int(s.get("n_orbits")), dt=s.get("dt"),
            method=s.get("method", str))

    def apply_config(self, c: CubeSatConfig):
        g, o, s = self.f_geo.vars, self.f_orb.vars, self.f_sim.vars
        g["name"].set(c.name); g["size"].set(c.size); g["long_axis"].set(c.long_axis)
        g["panel_material"].set(c.panel_material); g["panel_thickness"].set(c.panel_thickness * 1e3)
        g["panel_extra_areal_mass"].set(c.panel_extra_areal_mass); g["G_edge"].set(c.G_edge)
        g["eps_internal"].set(c.eps_internal); g["cell_efficiency"].set(c.cell_efficiency)
        for fn, (v1, v2) in self.face_vars.items():
            v1.set(self._coat_rev[c.faces[fn].coating]); v2.set(c.faces[fn].solar_cell_fraction)
        cols = self.comp.columns
        self.comp.set_rows([[getattr(cc, k) for k in cols] for cc in c.components])
        o["altitude_km"].set(c.altitude_km); o["beta_deg"].set(c.beta_deg); o["attitude"].set(c.attitude)
        o["env_case"].set(c.env_case)
        for k in ("solar_flux", "albedo", "earth_ir"):
            o[k].set("" if getattr(c, k) is None else getattr(c, k))
        s["n_orbits"].set(c.n_orbits); s["dt"].set(c.dt); s["method"].set(c.method)

    def load(self):
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if p:
            self.apply_config(CubeSatConfig.load(p))

    def save(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if p:
            self.config().save(p)

    # ---------------------------------------------------------------- run
    def run(self):
        try:
            cfg = self.config()
        except Exception as ex:
            messagebox.showerror("參數錯誤", str(ex))
            return
        run_async(self.app.root, self.app.status, lambda: simulate_cubesat(cfg), self._done, "立方衛星模擬中…")

    def _done(self, res):
        self.result = res
        self.app.last_results["cubesat"] = res
        self.show_plot(self.plot.sel.get())
        self.summary.delete("1.0", "end")
        lines = [f"{'節點':<22}{'最低°C':>9}{'最高°C':>9}{'平均°C':>9}  容許範圍"]
        for r in res.summary_table():
            lim = "" if r["limit_min"] is None else f"{r['limit_min']:.0f}~{r['limit_max']:.0f}  {'OK' if r['within_limits'] else '超出!'}"
            lines.append(f"{r['node']:<22}{r['min']:9.1f}{r['max']:9.1f}{r['mean']:9.1f}  {lim}")
        e = res.transient.energy
        lines.append(f"週期 {res.period / 60:.1f} min；地影 {res.fluxes['eclipse'].mean() * 100:.1f}%；平均發電 {res.electrical.mean():.2f} W；"
                     f"能量不平衡 {e['relative_imbalance'] * 100:.3f}%；週期收斂 {res.periodic_convergence():.2f} K")
        self.summary.insert("end", "\n".join(lines))

    def show_plot(self, name):
        self.slider.pack_forget()
        if name == "β 角年變化":
            if self.beta_data is None:
                self.beta_calc()
                return
            d, b, title = self.beta_data
            self.plot.show(P.fig_beta_history(d, b, title=title))
            return
        if self.result is None:
            return
        r = self.result
        if name.startswith("溫度歷時"):
            fig = P.fig_cubesat_temperatures(r)
        elif name.startswith("各面"):
            fig = P.fig_cubesat_fluxes(r)
        elif name.startswith("軌道"):
            fig = P.fig_orbit_3d(r)
        elif name.startswith("機體"):
            self.slider.pack(fill="x")
            fig = self._fig3d()
        else:
            fig = P.fig_cubesat_limits(r)
        self.plot.show(fig)

    def _fig3d(self):
        r = self.result
        tr = r.transient
        i0 = int(np.searchsorted(tr.t, tr.t[-1] - r.period))
        k = i0 + int((len(tr.t) - 1 - i0) * float(self.slider.get()) / 100)
        return P.fig_cubesat_3d(r, k)

    def _update_3d(self):
        if self.result is not None and self.plot.sel.get().startswith("機體"):
            self.plot.show(self._fig3d())

    def export_gif(self):
        if self.result is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif")])
        if not p:
            return
        res = self.result
        run_async(self.app.root, self.app.status, lambda: P.export_cubesat_gif(res, p), lambda _: None, "產生動畫中…")

    def export_csv(self):
        if self.result is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if p:
            self.result.transient.to_csv(p, [n for n in self.result.network.names if n != "SPACE"])

    def beta_calc(self):
        from .orbit import beta_history, sso_inclination
        f = self.f_beta
        h = self.f_orb.get("altitude_km") * 1e3
        inc = f.get("incl")
        inc = sso_inclination(h) if inc is None else math.radians(inc)
        start = dt.datetime.fromisoformat(f.get("date", str))
        d, b = beta_history(start, 365, h, inc, math.radians(f.get("raan")))
        self.beta_data = (d, b, f"β 角：h={h / 1e3:.0f} km, i={math.degrees(inc):.2f}°, 起始 {start.date()}（含 J2 進動）")
        self.plot.sel.set("β 角年變化")
        self.show_plot("β 角年變化")


# ============================================================================ Rocket tab
class RocketTab(ttk.Frame):
    PLOTS = ["彈道（高度/速度/馬赫/動壓）", "氣動加熱與外表面溫度", "壁面與酬載溫度", "壁厚溫度分布"]

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.result = None
        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left = ScrollFrame(pw, width=470)
        pw.add(left, weight=0)
        right = ttk.Frame(pw)
        pw.add(right, weight=1)
        L = left.inner
        bar = ttk.Frame(L)
        bar.pack(fill="x", pady=4)
        ttk.Button(bar, text="▶ 執行模擬", command=self.run).pack(side="left", padx=2)
        ttk.Button(bar, text="載入設定", command=self.load).pack(side="left", padx=2)
        ttk.Button(bar, text="儲存設定", command=self.save).pack(side="left", padx=2)
        ttk.Button(bar, text="匯出 CSV", command=self.export_csv).pack(side="left", padx=2)

        c = RocketThermalConfig()
        rk = c.rocket
        f = self.f_rk = Form(L, "火箭與推進")
        f.entry("name", "名稱", rk.name, 20)
        f.entry("diameter", "直徑 [m]", rk.diameter)
        f.entry("dry_mass", "乾重 [kg]", rk.dry_mass)
        f.entry("propellant_mass", "推進劑質量 [kg]", rk.propellant_mass)
        f.entry("thrust", "平均推力 [N]", rk.thrust)
        f.entry("burn_time", "燃燒時間 [s]", rk.burn_time)
        f.entry("thrust_curve", "推力曲線 CSV（選用）", "", 24, tip="t[s],F[N]")
        f.entry("launch_elevation_deg", "發射仰角 [°]", rk.launch_elevation_deg)
        f.entry("rail_length", "導軌長度 [m]", rk.rail_length)
        f.entry("launch_altitude", "發射場海拔 [m]", rk.launch_altitude)
        f.combo("stop_at", "彈道終止", ["apogee", "ground"], rk.stop_at, 8, tip="ground=含無傘再入")
        f = self.f_th = Form(L, "熱分析設定")
        f.entry("T_initial_C", "初始溫度 [°C]", c.T_initial_C, tip="發射台浸潤溫度")
        f.entry("post_flight_s", "彈道後延長時間 [s]", c.post_flight_s)
        f.entry("dt", "熱分析步長 [s]", c.dt)
        f.check("solar", "計入太陽輻射", c.solar)
        ttk.Label(L, text="加熱站位（每站一層壁；多層請用 JSON 設定）").pack(anchor="w", padx=6)
        cols = ["name", "kind", "x", "nose_radius", "cone_half_angle_deg", "material", "thickness_mm", "n_cells",
                "area", "eps_out", "alpha_out", "inner", "regime", "T_max_C"]
        heads = ["名稱", "類型", "x [m]", "鼻半徑 m", "錐半角°", "材料", "厚 mm", "格數", "面積 m²", "ε外", "α外", "內側",
                 "流態", "上限°C"]
        self.st = EditableTree(L, cols, heads, [150, 80, 50, 60, 55, 140, 50, 40, 55, 40, 40, 70, 70, 55],
                               choices=dict(kind=["stagnation", "cone", "cylinder"], material=list(MATERIALS),
                                            inner=["adiabatic", "payload"], regime=["auto", "laminar", "turbulent"]),
                               defaults=["新站位", "cylinder", 1.5, 0.005, 10, "Al 6061-T6", 2.5, 6, 0.2, 0.85, 0.6,
                                         "adiabatic", "auto", 150])
        self.st.pack(fill="x", padx=4)
        self.st.set_rows([self._st_row(s) for s in c.stations])
        p = c.payload
        f = self.f_pl = Form(L, "酬載（航電 / 立方衛星）")
        f.entry("pname", "名稱", p.name, 24)
        f.entry("mass", "質量 [kg]", p.mass)
        f.entry("cp", "比熱 [J/kgK]", p.cp)
        f.entry("power", "功耗 [W]", p.power)
        f.entry("area", "輻射面積 [m²]", p.area)
        f.entry("emissivity", "發射率 ε", p.emissivity)
        f.entry("G_mount", "安裝導熱 [W/K]", p.G_mount)
        f.entry("h_conv_sl", "艙內自然對流 h(海平面) [W/m²K]", p.h_conv_sl)
        f.entry("T_max_C", "酬載上限 [°C]", p.T_max_C)

        self.plot = PlotPanel(right, self.PLOTS, self.show_plot)
        self.plot.pack(fill="both", expand=True)
        self.st_sel = tk.StringVar()
        self.st_combo = ttk.Combobox(self.plot.bottom, textvariable=self.st_sel, state="readonly", width=40)
        self.st_combo.bind("<<ComboboxSelected>>", lambda e: self.show_plot(self.plot.sel.get()))
        self.summary = tk.Text(right, height=8, font=("Consolas", 9))
        self.summary.pack(fill="x")

    @staticmethod
    def _st_row(s: WallStation):
        l0 = s.layers[0]
        return [s.name, s.kind, s.x, s.nose_radius, s.cone_half_angle_deg, l0.material, l0.thickness * 1e3, l0.n_cells,
                s.area, s.eps_out, s.alpha_out, s.inner, s.regime, s.T_max_C]

    def config(self) -> RocketThermalConfig:
        f = self.f_rk
        tc = None
        path = f.get("thrust_curve", str).strip()
        if path:
            tc = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)[:, :2].tolist()
        rk = RocketConfig(name=f.get("name", str), diameter=f.get("diameter"), dry_mass=f.get("dry_mass"),
                          propellant_mass=f.get("propellant_mass"), thrust=f.get("thrust"), burn_time=f.get("burn_time"),
                          thrust_curve=tc, launch_elevation_deg=f.get("launch_elevation_deg"),
                          rail_length=f.get("rail_length"), launch_altitude=f.get("launch_altitude"),
                          stop_at=f.get("stop_at", str))
        if tc:
            rk.burn_time = float(tc[-1][0])
        st = []
        for r in self.st.rows():
            st.append(WallStation(r[0], r[1], float(r[2]), float(r[3]), float(r[4]), layers=[Layer(r[5], float(r[6]) / 1e3, int(float(r[7])))],
                                  area=float(r[8]), eps_out=float(r[9]), alpha_out=float(r[10]), inner=r[11], regime=r[12],
                                  T_max_C=float(r[13])))
        p = self.f_pl
        pl = PayloadSpec(p.get("pname", str), p.get("mass"), p.get("cp"), p.get("power"), p.get("area"), p.get("emissivity"),
                         p.get("G_mount"), p.get("h_conv_sl"), p.get("T_max_C"))
        t = self.f_th
        return RocketThermalConfig(rocket=rk, stations=st, payload=pl, T_initial_C=t.get("T_initial_C"),
                                   post_flight_s=t.get("post_flight_s"), dt=t.get("dt"), solar=bool(t.vars["solar"].get()))

    def apply_config(self, c: RocketThermalConfig):
        f = self.f_rk.vars
        rk = c.rocket
        for k in ("name", "diameter", "dry_mass", "propellant_mass", "thrust", "burn_time", "launch_elevation_deg",
                  "rail_length", "launch_altitude", "stop_at"):
            f[k].set(getattr(rk, k))
        f["thrust_curve"].set("")
        self.st.set_rows([self._st_row(s) for s in c.stations])
        p = self.f_pl.vars
        p["pname"].set(c.payload.name)
        for k in ("mass", "cp", "power", "area", "emissivity", "G_mount", "h_conv_sl", "T_max_C"):
            p[k].set(getattr(c.payload, k))
        t = self.f_th.vars
        t["T_initial_C"].set(c.T_initial_C); t["post_flight_s"].set(c.post_flight_s); t["dt"].set(c.dt); t["solar"].set(c.solar)
        self._loaded = c

    def load(self):
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if p:
            self.apply_config(RocketThermalConfig.load(p))

    def save(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if p:
            self.config().save(p)

    def run(self):
        try:
            cfg = self.config()
            if getattr(self, "_loaded", None) is not None and self._loaded.rocket.thrust_curve and not self.f_rk.get("thrust_curve", str):
                cfg.rocket.thrust_curve = self._loaded.rocket.thrust_curve
            # keep multi-layer walls from a loaded JSON if the GUI row was not changed
            if getattr(self, "_loaded", None) is not None:
                for s_new in cfg.stations:
                    for s_old in self._loaded.stations:
                        if s_old.name == s_new.name and len(s_old.layers) > 1 and s_old.layers[0].material == s_new.layers[0].material:
                            s_new.layers = s_old.layers
        except Exception as ex:
            messagebox.showerror("參數錯誤", str(ex))
            return
        run_async(self.app.root, self.app.status, lambda: simulate_rocket(cfg), self._done, "火箭模擬中…")

    def _done(self, res):
        self.result = res
        self.app.last_results["rocket"] = res
        names = [s.name for s in res.config.stations]
        self.st_combo.configure(values=names)
        if self.st_sel.get() not in names:
            self.st_sel.set(names[min(1, len(names) - 1)])
        self.show_plot(self.plot.sel.get())
        tj = res.trajectory
        lines = [f"遠地點 {tj.apogee / 1e3:.2f} km｜最大速度 {tj.V.max():.0f} m/s｜最大馬赫 {tj.mach.max():.2f}｜最大動壓 {tj.qdyn.max() / 1e3:.0f} kPa｜Isp {res.config.rocket.isp():.0f} s",
                 f"{'位置':<26}{'外表面最高°C':>12}{'內表面最高°C':>12}{'最大q kW/m²':>12}  上限"]
        for r in res.summary_table():
            q = "" if r["q_max_kW"] is None else f"{r['q_max_kW']:12.1f}"
            lines.append(f"{r['node']:<26}{r['T_out_max']:12.1f}{r['T_in_max']:12.1f}{q:>12}  {r['limit_max']:.0f} {'OK' if r['within_limits'] else '超出!'}")
        lines.append(f"能量不平衡 {res.transient.energy['relative_imbalance'] * 100:.4f}%（酬載列：最高 / 最低溫）")
        self.summary.delete("1.0", "end")
        self.summary.insert("end", "\n".join(lines))

    def show_plot(self, name):
        self.st_combo.pack_forget()
        if self.result is None:
            return
        r = self.result
        if name.startswith("彈道"):
            fig = P.fig_trajectory(r.trajectory)
        elif name.startswith("氣動"):
            fig = P.fig_rocket_heating(r)
        elif name.startswith("壁面"):
            fig = P.fig_rocket_wall_temps(r)
        else:
            self.st_combo.pack(side="left")
            names = [s.name for s in r.config.stations]
            k = names.index(self.st_sel.get()) if self.st_sel.get() in names else 0
            fig = P.fig_rocket_wall_profile(r, k)
        self.plot.show(fig)

    def export_csv(self):
        if self.result is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if p:
            self.result.transient.to_csv(p, [n for n in self.result.network.names
                                             if not n.endswith("T_recovery") and n not in ("EARTH", "SKY")])


# ============================================================================ Correlation tab
class CorrelationTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.test = None
        self.comp = None
        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left = ScrollFrame(pw, width=470)
        pw.add(left, weight=0)
        right = ttk.Frame(pw)
        pw.add(right, weight=1)
        L = left.inner
        txt = ("步驟：1) 先在『立方衛星』或『火箭』頁執行與試驗相同條件之模擬；2) 載入試驗 CSV（第一欄時間，其餘為各感測器 °C）；"
               "3) 指定每個感測器對應的模型節點；4) 比對；5)（立方衛星）可自動校準不確定參數。")
        ttk.Label(L, text=txt, wraplength=440, foreground="#333").pack(fill="x", padx=6, pady=4)
        f = self.f = Form(L, "試驗資料")
        f.combo("source", "比對模型", ["cubesat", "rocket"], "cubesat", 10)
        f.combo("unit", "CSV 時間單位", ["s", "min", "h"], "s", 6)
        f.entry("offset", "時間偏移 [s]", 0.0, tip="試驗 t=0 對應之模型時間")
        f.entry("c_mean", "準則 |平均ΔT| ≤ [K]", 2.0)
        f.entry("c_std", "準則 σ(ΔT) ≤ [K]", 3.0)
        f.entry("c_max", "準則 單點 |ΔT| ≤ [K]", 5.0)
        b = ttk.Frame(L)
        b.pack(fill="x", padx=4)
        ttk.Button(b, text="載入試驗 CSV", command=self.load_csv).pack(side="left", padx=2)
        ttk.Button(b, text="產生示範試驗檔", command=self.make_demo).pack(side="left", padx=2)
        ttk.Button(b, text="▶ 比對", command=self.compare).pack(side="left", padx=2)
        self.map_frame = ttk.LabelFrame(L, text="感測器 → 模型節點", padding=6)
        self.map_frame.pack(fill="x", padx=4, pady=4)
        self.map_vars = {}
        cal = Form(L, "自動校準（立方衛星，Nelder–Mead 最小化 RMS）")
        self.cal = cal
        cal.check("k_G_edge", "相鄰面板導熱 G_edge", True)
        cal.check("k_eps", "內部發射率 ε_internal", True)
        cal.check("k_Gm", "元件安裝導熱倍率", False)
        cal.check("k_P", "元件功耗倍率", False)
        cal.entry("iters", "最大疊代數", 60)
        ttk.Button(cal.frame, text="▶ 執行校準", command=self.calibrate).grid(row=cal.r, column=0, sticky="w")
        self.plot = PlotPanel(right, ["模型 vs 試驗"], lambda n: None)
        self.plot.pack(fill="both", expand=True)
        self.out = tk.Text(right, height=10, font=("Consolas", 9))
        self.out.pack(fill="x")

    def _model(self):
        src = self.f.get("source", str)
        r = self.app.last_results.get(src)
        if r is None:
            raise RuntimeError("請先在對應頁面執行模擬。")
        tr = r.transient
        nodes = [n for n in tr.names if n not in ("SPACE", "EARTH", "SKY") and not n.endswith("T_recovery")]
        return r, tr.t, {n: tr.T_C(n) for n in nodes}

    def load_csv(self, path=None):
        from .correlation import read_test_csv
        path = path or filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not path:
            return
        self.test = read_test_csv(path, self.f.get("unit", str))
        for w in self.map_frame.winfo_children():
            w.destroy()
        try:
            _, _, mT = self._model()
            nodes = list(mT)
        except RuntimeError:
            nodes = []
        self.map_vars = {}
        for k, s in enumerate(self.test[1]):
            ttk.Label(self.map_frame, text=s).grid(row=k, column=0, sticky="w")
            v = tk.StringVar(value=s if s in nodes else (nodes[0] if nodes else ""))
            ttk.Combobox(self.map_frame, textvariable=v, values=nodes, width=30, state="readonly").grid(row=k, column=1)
            self.map_vars[s] = v
        self.app.status.set(f"已載入 {os.path.basename(path)}：{len(self.test[0])} 筆, {len(self.test[1])} 個感測器")

    def make_demo(self):
        """Twin experiment: synthetic 'test' from a model with perturbed parameters + noise (method demo only)."""
        r = self.app.last_results.get("cubesat")
        if r is None:
            messagebox.showinfo("提示", "請先在『立方衛星』頁執行一次模擬。")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="demo_twin_test.csv", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        from .correlation import make_twin_test
        make_twin_test(r.config, p)
        self.f.vars["source"].set("cubesat")
        self.load_csv(p)
        messagebox.showinfo("示範檔", "已產生『雙生試驗』示範資料（以 G_edge×2、ε_internal−0.2 的模型加 0.3 K 雜訊生成），"
                                     "僅用來示範比對與校準流程，不是真實試驗資料。")

    def compare(self):
        from .correlation import compare
        if self.test is None:
            messagebox.showinfo("提示", "請先載入試驗 CSV。")
            return
        try:
            r, mt, mT = self._model()
        except RuntimeError as ex:
            messagebox.showinfo("提示", str(ex))
            return
        mapping = {s: v.get() for s, v in self.map_vars.items() if v.get()}
        crit = dict(mean=self.f.get("c_mean"), std=self.f.get("c_std"), sensor_max=self.f.get("c_max"))
        self.comp = compare(mt, mT, self.test[0], self.test[1], mapping, self.f.get("offset"), criteria=crit)
        self.plot.show(P.fig_correlation(self.comp))
        self._report(self.comp)

    def _report(self, comp, extra=""):
        lines = [f"{'感測器':<18}{'節點':<22}{'平均ΔT':>8}{'σ':>7}{'RMS':>7}{'最大|ΔT|':>9}  判定"]
        for s, d in comp["sensors"].items():
            lines.append(f"{s:<18}{d['node']:<22}{d['mean']:8.2f}{d['std']:7.2f}{d['rms']:7.2f}{d['max_abs']:9.2f}  {'OK' if d['passed'] else '超出'}")
        o = comp["overall"]
        lines.append(f"整體：平均 {o['mean']:+.2f} K, σ {o['std']:.2f} K, RMS {o['rms']:.2f} K, n={o['n']} → {'通過' if o['passed'] else '未通過'}")
        self.out.delete("1.0", "end")
        self.out.insert("end", "\n".join(lines) + extra)

    def calibrate(self):
        from .correlation import calibrate, compare
        if self.test is None or "cubesat" not in self.app.last_results:
            messagebox.showinfo("提示", "需要立方衛星模擬結果與試驗資料。")
            return
        base = self.app.last_results["cubesat"].config
        mapping = {s: v.get() for s, v in self.map_vars.items() if v.get()}
        keys = [k for k in ("k_G_edge", "k_eps", "k_Gm", "k_P") if self.cal.vars[k].get()]
        if not keys:
            return
        x0 = {"k_G_edge": base.G_edge, "k_eps": base.eps_internal, "k_Gm": 1.0, "k_P": 1.0}
        step = {"k_G_edge": 0.3 * base.G_edge + 0.05, "k_eps": 0.15, "k_Gm": 0.3, "k_P": 0.2}
        bounds = {"k_G_edge": (0.005, 20.0), "k_eps": (0.02, 1.0), "k_Gm": (0.05, 20.0), "k_P": (0.2, 3.0)}
        test = self.test
        offset = self.f.get("offset")
        iters = int(self.cal.get("iters"))

        def make(x):
            import copy
            c = copy.deepcopy(base)
            d = dict(zip(keys, x))
            if "k_G_edge" in d:
                c.G_edge = d["k_G_edge"]
            if "k_eps" in d:
                c.eps_internal = d["k_eps"]
            for cc in c.components:
                cc.G_mount *= d.get("k_Gm", 1.0)
                cc.power *= d.get("k_P", 1.0)
            return c

        def run_model(x):
            r = simulate_cubesat(make(x))
            tr = r.transient
            return tr.t, {n: tr.T_C(n) for n in tr.names}

        def job():
            out = calibrate(run_model, test[0], test[1], mapping, [x0[k] for k in keys], [step[k] for k in keys],
                            [bounds[k] for k in keys], offset, max_iter=iters)
            res = simulate_cubesat(make(out["x"]))
            return out, res

        def done(val):
            out, res = val
            self.app.last_results["cubesat"] = res
            self.app.tabs["cubesat"].result = res
            self.app.tabs["cubesat"].apply_config(res.config)
            _, mt, mT = self._model()
            self.comp = compare(mt, mT, test[0], test[1], mapping, offset,
                                criteria=dict(mean=self.f.get("c_mean"), std=self.f.get("c_std"), sensor_max=self.f.get("c_max")))
            self.plot.show(P.fig_correlation(self.comp))
            names = {"k_G_edge": "G_edge", "k_eps": "ε_internal", "k_Gm": "G_mount 倍率", "k_P": "功耗倍率"}
            txt = "\n校準結果（已套用到立方衛星頁）： " + ", ".join(f"{names[k]}={v:.4g}" for k, v in zip(keys, out["x"]))
            txt += f"；RMS={out['rms']:.3f} K；模型評估 {out['evaluations']} 次"
            self._report(self.comp, txt)

        run_async(self.app.root, self.app.status, job, done, "校準中（每次評估需重新模擬）…")


# ============================================================================ V&V tab
class ValidationTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.results = []
        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Button(top, text="▶ 執行全部驗證案例", command=self.run).pack(side="left", padx=4, pady=4)
        ttk.Button(top, text="產生驗證報告 HTML", command=self.report).pack(side="left", padx=4)
        ttk.Label(top, text="A=解析解驗證  B=標準/文獻基準  C=獨立方法交叉比對  D=模型一致性", foreground="gray").pack(side="left", padx=10)
        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)
        lf = ttk.Frame(pw)
        pw.add(lf, weight=0)
        self.tree = ttk.Treeview(lf, columns=("id", "title", "cat", "ok"), show="headings", height=20)
        for c, h, w in (("id", "ID", 45), ("title", "案例", 330), ("cat", "類別", 90), ("ok", "判定", 55)):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w" if c == "title" else "center")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.select)
        rf = ttk.Frame(pw)
        pw.add(rf, weight=1)
        self.plot = PlotPanel(rf, ["驗證圖"], lambda n: None)
        self.plot.pack(fill="both", expand=True)
        self.txt = tk.Text(rf, height=11, font=("Microsoft JhengHei", 9), wrap="word")
        self.txt.pack(fill="x")

    def run(self):
        from .validation import run_all
        run_async(self.app.root, self.app.status, run_all, self._done, "執行驗證案例中（約 30 秒）…")

    def _done(self, results):
        self.results = results
        self.tree.delete(*self.tree.get_children())
        for k, r in enumerate(results):
            self.tree.insert("", "end", iid=str(k), values=(r.cid, r.title, r.category, "✔ 通過" if r.passed else "✘ 未過"))
        n = sum(r.passed for r in results)
        self.app.status.set(f"驗證完成：{n}/{len(results)} 通過")

    def select(self, _=None):
        sel = self.tree.selection()
        if not sel:
            return
        r = self.results[int(sel[0])]
        self.plot.show(r.fig)
        self.txt.delete("1.0", "end")
        lines = [f"{r.cid} {r.title}  [{r.category}]", f"參考依據：{r.reference}", f"說明：{r.description}", ""]
        for m in r.metrics:
            lines.append(f"  {'✔' if m.passed else '✘'} {m.name}: {m.value:.4g} {m.unit}（容許 {m.tol_text()}）")
        self.txt.insert("end", "\n".join(lines))

    def report(self):
        from .report import write_validation_report
        d = filedialog.askdirectory(title="選擇輸出資料夾")
        if not d:
            return
        res = self.results or None
        run_async(self.app.root, self.app.status, lambda: write_validation_report(d, res),
                  lambda p: messagebox.showinfo("完成", f"已輸出：{p}"), "產生報告中…")


# ============================================================================ app
class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title(APP_TITLE)
        self.root.geometry("1500x900")
        try:
            self.root.tk.call("tk", "scaling", 1.25)
        except tk.TclError:
            pass
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        default_font = ("Microsoft JhengHei UI", 9)
        self.root.option_add("*Font", default_font)
        self.status = tk.StringVar(value="就緒")
        self.last_results = {}
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True)
        self.tabs = dict(cubesat=CubeSatTab(nb, self), rocket=RocketTab(nb, self),
                         corr=CorrelationTab(nb, self), vv=ValidationTab(nb, self))
        nb.add(self.tabs["cubesat"], text="  立方衛星 CubeSat  ")
        nb.add(self.tabs["rocket"], text="  火箭 Rocket  ")
        nb.add(self.tabs["corr"], text="  試驗資料比對 / 校準  ")
        nb.add(self.tabs["vv"], text="  驗證 V&V  ")
        ttk.Label(self.root, textvariable=self.status, relief="sunken", anchor="w").pack(fill="x", side="bottom")

    def run(self):
        self.root.mainloop()


def main():
    App().run()


if __name__ == "__main__":
    main()
