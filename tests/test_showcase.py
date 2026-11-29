import os

import pytest

from thermal_sim.showcase import build_showcase_html, run_showcase, standalone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = os.path.join(ROOT, "validation_report")


@pytest.mark.skipif(not os.path.exists(os.path.join(VAL, "summary.json")),
                    reason="needs an existing validation report (python -m thermal_sim validate)")
def test_showcase_page(tmp_path):
    d = run_showcase(str(tmp_path), VAL, gif=False, progress=lambda *_: None)
    page = build_showcase_html(d, repo_url="https://github.com/example/cube-thermal", standalone_doc=True)
    assert page.startswith("<!doctype html>")
    assert "<title>Cube Thermal 模擬結果</title>" in page
    for name in ("cubesat_temperatures.png", "cubesat_envelope.png", "rocket_heating.png", "cubesat_body.png"):
        assert f"figures/{name}" in page
        assert (tmp_path / "figures" / name).exists()
    assert (tmp_path / "validation" / "index.html").exists()
    frag = build_showcase_html(d, standalone_doc=False)
    assert "<html" not in frag and "<body" not in frag
    assert len(d["cases"]) == 3


def test_standalone_wrapper():
    doc = standalone('<title>x</title><style>a{}</style><div class="wrap">body</div>')
    head, body = doc.split("</head>")
    assert "<title>x</title>" in head and 'class="wrap"' in body
