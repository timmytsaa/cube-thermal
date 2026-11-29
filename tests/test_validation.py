"""pytest wrapper around the V&V suite plus API round-trip tests.  Run:  python -m pytest -q"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

from thermal_sim import validation as V


@pytest.mark.parametrize("case", V.CASES, ids=[c.__name__ for c in V.CASES])
def test_validation_case(case):
    r = case()
    bad = [f"{m.name}={m.value:.4g} (tol {m.tol_text()})" for m in r.metrics if not m.passed]
    if r.category.startswith("M"):
        # measured-data cases: the verdict is a reported finding, not a code regression
        assert all(np.isfinite(m.value) for m in r.metrics)
        if not r.passed:
            pytest.xfail(f"{r.cid} exceeds its predeclared criteria (reported in the V&V report): {bad}")
        return
    assert r.passed, f"{r.cid} failed: {bad}"


def test_variable_capacitance_energy_and_constant_limit():
    """C_of_T returning a constant must reproduce the constant-C solution exactly."""
    from thermal_sim.network import ThermalNetwork
    sol = []
    for fn in (None, lambda T: 500.0):
        n = ThermalNetwork()
        n.add_node("a", 500.0, 400.0, C_of_T=fn)
        n.add_boundary("b", 300.0)
        n.add_conductor("a", "b", 2.0)
        sol.append(n.transient(600, 5.0).T_K("a"))
    assert np.max(np.abs(sol[0] - sol[1])) < 1e-9


def test_cubesat_config_roundtrip(tmp_path):
    from thermal_sim.cubesat import CubeSatConfig
    c = CubeSatConfig(size="6U", beta_deg=60, attitude="sun")
    p = tmp_path / "c.json"
    c.save(str(p))
    c2 = CubeSatConfig.load(str(p))
    assert c2.to_dict() == c.to_dict()


def test_rocket_config_roundtrip(tmp_path):
    from thermal_sim.rocket import RocketThermalConfig
    c = RocketThermalConfig()
    p = tmp_path / "r.json"
    c.save(str(p))
    assert RocketThermalConfig.load(str(p)).to_dict() == c.to_dict()


def test_examples_load():
    from thermal_sim.cubesat import CubeSatConfig
    from thermal_sim.rocket import RocketThermalConfig
    ex = os.path.join(os.path.dirname(__file__), "..", "examples")
    for f in os.listdir(ex):
        if f.startswith("cubesat") and f.endswith(".json"):
            CubeSatConfig.load(os.path.join(ex, f))
        if f.startswith("rocket") and f.endswith(".json"):
            RocketThermalConfig.load(os.path.join(ex, f))


def test_correlation_identity(tmp_path):
    """A model compared against its own (noise-free) output must give zero error."""
    from thermal_sim.correlation import compare, read_test_csv
    from thermal_sim.cubesat import CubeSatConfig, simulate_cubesat
    r = simulate_cubesat(CubeSatConfig(n_orbits=2, dt=60))
    p = tmp_path / "t.csv"
    r.transient.to_csv(str(p), ["+X", "Battery"])
    tt, tT = read_test_csv(str(p))
    tT = {k.replace("_C", ""): v for k, v in tT.items()}
    comp = compare(r.transient.t, {n: r.transient.T_C(n) for n in r.transient.names}, tt, tT, {"+X": "+X", "Battery": "Battery"})
    assert comp["overall"]["max_abs"] < 1e-3


def test_heater_thermostat():
    from thermal_sim.network import ThermalNetwork
    n = ThermalNetwork()
    n.add_node("bat", 200.0, 280.0)
    n.add_boundary("cold", 200.0)
    n.add_conductor("bat", "cold", 0.05)
    n.add_heater("bat", 10.0, T_on_C=0.0, T_off_C=5.0)
    r = n.transient(20000, 5.0)
    T = r.T_C("bat")[len(r.t) // 2:]
    assert T.min() > -0.5 and T.max() < 5.6
