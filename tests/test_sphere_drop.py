"""Expansion in the lattice anisotropy for spheres (theory/sphere_drop.py)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
import sphere_box as sb  # noqa: E402
import sphere_drop as sd  # noqa: E402

CASES = json.load(open(ROOT / "data/closure/sphere_drop.json"))


def test_against_spheres():
    e = []
    for c in CASES:
        for R, y, o in zip(c["R"], c["c4R"], c["theory"]):
            e.append(y / R - o["contour"] - c["B_flat"] + c["limit"]["contour"][0])
    assert len(e) == 14 and np.sqrt(np.mean(np.square(e))) < 0.45e-4 and np.abs(e).max() < 0.8e-4


def test_stored_case_and_turned_lattice():
    c = CASES[2]
    d = sd.Sphere(0.25, rmax=72.0).base(c["R"][0])
    a = d.fourfold(1, 1)["contour"]
    assert abs(a - c["theory"][0]["contour"]) < 2e-6
    assert d.fourfold(0, 0)["contour"] == 0 and abs(d.fourfold(-1, -1)["contour"] + a) < 1e-14


def test_link_sums(capsys):
    sd.operators()
    out = capsys.readouterr().out
    assert "differs" not in out and float(out.split()[-1]) < 1e-9


def test_stresses_of_the_outer_flow():
    """coefficients of the shape law of a sphere (Supplemental Material), and a wide cell"""
    assert np.allclose(sb.IN, [[39 / 4, -15], [-3 / 4, 9]], atol=1e-5) and np.allclose(sb.OUT, [[-48 / 5, 12], [3 / 5, -9]], atol=1e-5)
    assert np.abs(sb.cell(8.0, 6)[0] - sb.OUT).max() < 1e-4


def test_box_estimate_in_two_dimensions():
    """the estimate at fixed flux has the sign of the measured change between two boxes, and is too large in magnitude"""
    import drop_box as db

    rows = json.load(open(ROOT / "data/closure/drop_box.json"))
    assert len(rows) == 10 and all(r["estimate"] < r["measured"] < 0 and r["estimate"] > -0.6e-4 for r in rows)
    assert np.allclose(db.OUTER, [[-8, -2], [-2, -8]]) and np.allclose(db.INNER, [[8, 2], [2, 8]])
    assert np.abs(db.cell(8.0) - db.OUTER).max() < 2e-4
