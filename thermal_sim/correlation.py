"""Test-data import, model/test correlation statistics and parameter calibration.

Default correlation targets are values commonly quoted in European (ESA/ECSS) thermal
practice for thermal-balance-test correlation:
    |mean(T_model - T_test)| <= 2 K   and   std(T_model - T_test) <= 3 K
and for individual sensors |dT| <= 5 K.  They are configurable: confirm them against your
project's own thermal-control requirements specification before use.
"""
from __future__ import annotations

import csv
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_CRITERIA = dict(mean=2.0, std=3.0, sensor_max=5.0)


def _parse_time(s: str) -> float:
    s = s.strip()
    if ":" in s:
        parts = [float(p) for p in s.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        h, m, sec = parts[-3:]
        return h * 3600 + m * 60 + sec
    return float(s)


def read_test_csv(path: str, time_unit: str = "s") -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Read measured temperatures.

    Format: first column = time (seconds, minutes, hours, or HH:MM:SS), other columns = sensors
    in degC.  Lines starting with '#' are comments.  Empty cells are NaN.
    """
    scale = dict(s=1.0, min=60.0, h=3600.0)[time_unit]
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].lstrip().startswith("#")]
    header = [h.strip() for h in rows[0]]
    t = []
    data = {h: [] for h in header[1:]}
    for r in rows[1:]:
        t.append(_parse_time(r[0]) * (1.0 if ":" in r[0] else scale))
        for h, v in zip(header[1:], r[1:]):
            v = v.strip()
            data[h].append(float(v) if v not in ("", "nan", "NaN") else math.nan)
    t = np.array(t)
    t -= t[0] if len(t) else 0.0
    return t, {k: np.array(v) for k, v in data.items()}


def compare(model_t: np.ndarray, model_T: Dict[str, np.ndarray], test_t: np.ndarray,
            test_T: Dict[str, np.ndarray], mapping: Dict[str, str], t_offset: float = 0.0,
            t_window: Optional[Tuple[float, float]] = None, criteria: Optional[dict] = None) -> dict:
    """Compare model (degC) to test data (degC).

    mapping : sensor name -> model node name
    t_offset: model time corresponding to test t = 0
    """
    crit = dict(DEFAULT_CRITERIA, **(criteria or {}))
    sensors = {}
    all_d = []
    for sensor, node in mapping.items():
        tt = test_t
        Tt = test_T[sensor]
        m = np.isfinite(Tt)
        if t_window:
            m &= (tt >= t_window[0]) & (tt <= t_window[1])
        tm = tt[m] + t_offset
        inside = (tm >= model_t[0]) & (tm <= model_t[-1])
        tm = tm[inside]
        Tt = Tt[m][inside]
        Tm = np.interp(tm, model_t, model_T[node])
        d = Tm - Tt
        all_d.append(d)
        sensors[sensor] = dict(node=node, t=tm - t_offset, T_test=Tt, T_model=Tm, mean=float(d.mean()),
                               std=float(d.std()), rms=float(np.sqrt(np.mean(d * d))),
                               max_abs=float(np.abs(d).max()), passed=bool(np.abs(d).max() <= crit["sensor_max"]))
    D = np.concatenate(all_d) if all_d else np.array([0.0])
    overall = dict(mean=float(D.mean()), std=float(D.std()), rms=float(np.sqrt(np.mean(D * D))),
                   max_abs=float(np.abs(D).max()), n=int(D.size))
    overall["passed"] = bool(abs(overall["mean"]) <= crit["mean"] and overall["std"] <= crit["std"])
    return dict(sensors=sensors, overall=overall, criteria=crit)


def nelder_mead(f: Callable[[np.ndarray], float], x0: Sequence[float], step: Sequence[float],
                max_iter: int = 200, xtol: float = 1e-4, ftol: float = 1e-6, bounds=None):
    """Minimal Nelder-Mead simplex optimiser (no SciPy dependency)."""
    x0 = np.asarray(x0, float)
    n = len(x0)
    lo = np.array([b[0] for b in bounds]) if bounds else np.full(n, -np.inf)
    hi = np.array([b[1] for b in bounds]) if bounds else np.full(n, np.inf)
    clip = lambda x: np.clip(x, lo, hi)
    pts = [clip(x0)] + [clip(x0 + np.eye(n)[i] * step[i]) for i in range(n)]
    vals = [f(p) for p in pts]
    hist = [(pts[0].copy(), vals[0])]
    for it in range(max_iter):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        hist.append((pts[0].copy(), vals[0]))
        if np.max(np.abs(np.array(pts[1:]) - pts[0])) < xtol and abs(vals[-1] - vals[0]) < ftol:
            break
        c = np.mean(pts[:-1], 0)
        xr = clip(c + (c - pts[-1]))
        fr = f(xr)
        if fr < vals[0]:
            xe = clip(c + 2 * (c - pts[-1]))
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = clip(c + 0.5 * (pts[-1] - c))
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = clip(pts[0] + 0.5 * (pts[i] - pts[0]))
                    vals[i] = f(pts[i])
    k = int(np.argmin(vals))
    return pts[k], vals[k], hist


def calibrate(run_model: Callable[[np.ndarray], Tuple[np.ndarray, Dict[str, np.ndarray]]],
              test_t, test_T, mapping, x0, step, bounds=None, t_offset=0.0, t_window=None, max_iter=80):
    """Tune model parameters x to minimise RMS(model - test).

    run_model(x) -> (model_t, {node: T_degC})
    """
    cache = {}

    def cost(x):
        key = tuple(np.round(x, 10))
        if key not in cache:
            mt, mT = run_model(x)
            cache[key] = compare(mt, mT, test_t, test_T, mapping, t_offset, t_window)["overall"]["rms"]
        return cache[key]

    x, fval, hist = nelder_mead(cost, x0, step, max_iter=max_iter, bounds=bounds)
    return dict(x=x, rms=fval, history=hist, evaluations=len(cache))


def make_twin_test(cfg, path: str, noise: float = 0.3, seed: int = 0, sample_dt: float = 60.0,
                   sensors=None, G_edge_factor: float = 2.0, eps_shift: float = -0.2):
    """Write a synthetic 'twin experiment' test file (METHOD DEMONSTRATION ONLY - not real data).

    The 'truth' model is the given CubeSat configuration with G_edge multiplied by
    G_edge_factor and eps_internal shifted by eps_shift; Gaussian sensor noise is added.
    Calibrating the nominal model against this file should recover those parameters.
    """
    import copy
    from .cubesat import simulate_cubesat
    c = copy.deepcopy(cfg)
    c.G_edge *= G_edge_factor
    c.eps_internal = float(np.clip(c.eps_internal + eps_shift, 0.05, 1.0))
    r = simulate_cubesat(c)
    tr = r.transient
    sensors = sensors or (["+X", "-Y", "+Z"] + [cc.name for cc in cfg.components])
    t = np.arange(0.0, tr.t[-1] + 1e-9, sample_dt)
    rng = np.random.default_rng(seed)
    cols = [t] + [np.interp(t, tr.t, tr.T_C(s)) + rng.normal(0, noise, t.size) for s in sensors]
    hdr = ("# SYNTHETIC twin-experiment data generated by thermal_sim.correlation.make_twin_test "
           f"(truth: G_edge={c.G_edge:.4g} W/K, eps_internal={c.eps_internal:.3g}, noise {noise} K) - NOT real test data\n"
           "time_s," + ",".join(sensors))
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=hdr, comments="", fmt="%.4f")
    return dict(G_edge=c.G_edge, eps_internal=c.eps_internal, sensors=sensors)
