"""Command-line interface.

  python -m thermal_sim gui
  python -m thermal_sim cubesat  [--config examples/cubesat_3U.json] [--out results/cubesat]
  python -m thermal_sim rocket   [--config examples/rocket_default.json] [--out results/rocket]
  python -m thermal_sim validate [--out validation_report] [--no-twin]
  python -m thermal_sim correlate --config cfg.json --test test.csv [--map map.json] [--offset 0] [--out dir]
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _savefig(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    print("  ", p)


def cmd_cubesat(a):
    from . import plotting as P
    from .cubesat import CubeSatConfig, simulate_cubesat
    cfg = CubeSatConfig.load(a.config) if a.config else CubeSatConfig()
    print(f"CubeSat: {cfg.name}  h={cfg.altitude_km} km  beta={cfg.beta_deg} deg  attitude={cfg.attitude}  env={cfg.env_case}")
    r = simulate_cubesat(cfg)
    os.makedirs(a.out, exist_ok=True)
    print(f"period {r.period / 60:.2f} min, eclipse {r.fluxes['eclipse'].mean() * 100:.1f} %, "
          f"energy imbalance {r.transient.energy['relative_imbalance'] * 100:.4f} %, periodic convergence {r.periodic_convergence():.3f} K")
    print(f"{'node':<22}{'min C':>8}{'max C':>8}{'mean C':>8}  limits")
    for row in r.summary_table():
        lim = "" if row["limit_min"] is None else f"{row['limit_min']}..{row['limit_max']}  {'OK' if row['within_limits'] else 'EXCEEDED'}"
        print(f"{row['node']:<22}{row['min']:8.1f}{row['max']:8.1f}{row['mean']:8.1f}  {lim}")
    _savefig(P.fig_cubesat_temperatures(r), a.out, "temperatures.png")
    _savefig(P.fig_cubesat_fluxes(r), a.out, "fluxes.png")
    _savefig(P.fig_orbit_3d(r), a.out, "orbit_3d.png")
    _savefig(P.fig_cubesat_3d(r), a.out, "body_3d.png")
    _savefig(P.fig_cubesat_limits(r), a.out, "limits.png")
    if a.gif:
        P.export_cubesat_gif(r, os.path.join(a.out, "body_3d.gif"))
    r.transient.to_csv(os.path.join(a.out, "temperatures.csv"), [n for n in r.network.names if n != "SPACE"])
    cfg.save(os.path.join(a.out, "config_used.json"))


def cmd_rocket(a):
    from . import plotting as P
    from .rocket import RocketThermalConfig, simulate_rocket
    cfg = RocketThermalConfig.load(a.config) if a.config else RocketThermalConfig()
    r = simulate_rocket(cfg)
    tj = r.trajectory
    os.makedirs(a.out, exist_ok=True)
    print(f"apogee {tj.apogee / 1e3:.2f} km, Vmax {tj.V.max():.0f} m/s, Mach max {tj.mach.max():.2f}, "
          f"q max {tj.qdyn.max() / 1e3:.0f} kPa, Isp {cfg.rocket.isp():.0f} s")
    for row in r.summary_table():
        print(f"  {row['node']:<30} Tout,max={row['T_out_max']:7.1f} C  Tin,max={row['T_in_max']:7.1f} C  "
              f"limit {row['limit_max']} {'OK' if row['within_limits'] else 'EXCEEDED'}")
    _savefig(P.fig_trajectory(tj), a.out, "trajectory.png")
    _savefig(P.fig_rocket_heating(r), a.out, "heating.png")
    _savefig(P.fig_rocket_wall_temps(r), a.out, "wall_temperatures.png")
    for k, st in enumerate(cfg.stations):
        _savefig(P.fig_rocket_wall_profile(r, k), a.out, f"wall_profile_{k}.png")
    r.transient.to_csv(os.path.join(a.out, "temperatures.csv"),
                       [n for n in r.network.names if not n.endswith("T_recovery") and n not in ("EARTH", "SKY")])
    cfg.save(os.path.join(a.out, "config_used.json"))


def cmd_validate(a):
    from .report import write_validation_report
    from .validation import run_all

    def pr(k, n, r):
        print(f"[{k:2d}/{n}] {r.cid} {'PASS' if r.passed else 'FAIL'}  {r.title}  ({r.runtime:.1f} s)")
        for m in r.metrics:
            print(f"        {'ok ' if m.passed else 'BAD'} {m.name}: {m.value:.4g} {m.unit}  (tol {m.tol_text()})")

    res = run_all(pr)
    p = write_validation_report(a.out, res, twin=not a.no_twin)
    n = sum(r.passed for r in res)
    print(f"\n{n}/{len(res)} cases passed.  Report: {p}")
    return 0 if n == len(res) else 1


def cmd_correlate(a):
    from . import plotting as P
    from .correlation import compare, read_test_csv
    from .cubesat import CubeSatConfig, simulate_cubesat
    cfg = CubeSatConfig.load(a.config)
    r = simulate_cubesat(cfg)
    tt, tT = read_test_csv(a.test, a.time_unit)
    mapping = json.load(open(a.map, encoding="utf-8")) if a.map else {s: s for s in tT if s in r.network.names}
    comp = compare(r.transient.t, {n: r.transient.T_C(n) for n in r.network.names}, tt, tT, mapping, a.offset)
    o = comp["overall"]
    for s, d in comp["sensors"].items():
        print(f"  {s:<20} -> {d['node']:<22} mean {d['mean']:+6.2f}  std {d['std']:5.2f}  max {d['max_abs']:5.2f} K")
    print(f"overall mean {o['mean']:+.2f} K, std {o['std']:.2f} K, RMS {o['rms']:.2f} K -> {'PASS' if o['passed'] else 'FAIL'}")
    os.makedirs(a.out, exist_ok=True)
    _savefig(P.fig_correlation(comp), a.out, "correlation.png")


def cmd_showcase(a):
    from .showcase import write_showcase
    path, _ = write_showcase(a.out, a.validation, repo_url=a.repo, site_url=a.site, gif=not a.no_gif)
    print(f"Showcase page: {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="thermal_sim", description="CubeSat & rocket thermal-balance simulator")
    sp = ap.add_subparsers(dest="cmd")
    sp.add_parser("gui")
    p = sp.add_parser("cubesat"); p.add_argument("--config"); p.add_argument("--out", default="results/cubesat")
    p.add_argument("--gif", action="store_true")
    p = sp.add_parser("rocket"); p.add_argument("--config"); p.add_argument("--out", default="results/rocket")
    p = sp.add_parser("validate"); p.add_argument("--out", default="validation_report"); p.add_argument("--no-twin", action="store_true")
    p = sp.add_parser("correlate"); p.add_argument("--config", required=True); p.add_argument("--test", required=True)
    p.add_argument("--map"); p.add_argument("--offset", type=float, default=0.0); p.add_argument("--time-unit", default="s")
    p.add_argument("--out", default="results/correlation")
    p = sp.add_parser("showcase"); p.add_argument("--out", default="docs")
    p.add_argument("--validation", default="validation_report"); p.add_argument("--repo"); p.add_argument("--site")
    p.add_argument("--no-gif", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in (None, "gui"):
        from .gui import main as gui_main
        gui_main()
        return 0
    import matplotlib
    matplotlib.use("Agg")
    return {"cubesat": cmd_cubesat, "rocket": cmd_rocket, "validate": cmd_validate, "correlate": cmd_correlate,
            "showcase": cmd_showcase}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
