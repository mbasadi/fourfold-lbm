"""Drops at rest (solver/rest2d.c, theory/rest_drops.py)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
import rest_drops as rd  # noqa: E402


def test_flat():
    F = json.load(open(ROOT / "data/closure/rest_flat.json"))
    a, b = (rd.tension(t, 4.0)[0] for t in (0.01, np.pi / 4 - 0.01))
    assert abs((a - b) / (a + b) - F["4"]["T4_over_sigma"]) < 1e-6  # tension along the axis and the diagonal
    assert abs(F["5"]["T4_over_sigma"] / F["5"]["leading"] - 1) < 0.15


def test_both_schemes_share_the_rest_state(tmp_path):
    exe = ROOT / "solver/rest2d"
    run = lambda s, out, **e: subprocess.run([exe, str(s), "48", "10.3", "0", "60000", "1e-14", out, "1.0", "0.25", "3", "1.0", "0.2", "0.01"], check=True, capture_output=True, text=True, env=os.environ | e)  # noqa: E731
    run(2, tmp_path / "lf.bin")
    run(1, tmp_path / "guo.bin", INIT=str(tmp_path / "lf.bin"))
    run(0, tmp_path / "std.bin", INIT=str(tmp_path / "lf.bin"))
    a, b, c = (np.fromfile(tmp_path / f"{n}.bin").reshape(5, 48, 48) for n in ("lf", "guo", "std"))
    assert np.abs(a[1:3]).max() < 1e-13 and np.abs(b[1:3]).max() < 1e-13 and np.abs(a[0] - b[0]).max() < 1e-12
    assert np.abs(c[0] - a[0]).max() > 0.01  # the standard scheme does not hold it


def test_drops_follow_the_prediction():
    v = [r for r in json.load(open(ROOT / "data/closure/rest_drops.json"))["rows"] if r["D"] in ("3", "4") and r["Rt"] <= 40]
    assert len(v) >= 10 and all(r["corr"] > 0.95 and 0.85 < r["slope"] < 1.05 for r in v)
    assert all(abs(r["mean"] / r["T4"] - 1) < 0.02 for r in v if r["D"] == "4")
