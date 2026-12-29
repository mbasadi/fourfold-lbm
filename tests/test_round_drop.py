"""Expansion in the lattice anisotropy (theory/round_drop.py): a drop of finite radius against stored drops, and two limits."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
import round_drop as rd  # noqa: E402


def test_against_drops():
    f = next(f for f in json.load(open(ROOT / "data/closure/symmetric_drops.json"))["fits"] if f["set"] == "slow" and f["G"] == -5.5 and f["Lambda"] == 0.25)
    for R, y, m in list(zip(f["R"], f["aeqR"], f["m"]))[:3]:
        o = rd.drop("G-5.5", 0.25, R)
        assert abs(o["a4"] * R - y) < 3e-4 and abs(o["m"] - m) < 1.2e-5
        assert abs(o["aF"] + o["aC"] - o["a4"]) < 1e-12


def test_round_drop_at_isotropic_weights():
    """without the cos 4 alpha part of the weights the drop is round; a lattice turned by 45 degrees changes the sign of a4"""
    d = rd.Drop(0.25, rmax=80.0, nchi=20).base(16.0, 2.247, 0.0558, 2.85)
    a = d.fourfold(1, 1)["a4"]
    assert d.fourfold(0, 0)["a4"] == 0 and abs(d.fourfold(-1, -1)["a4"] + a) < 1e-14 and abs(a) > 1e-3


def test_harmonic_operator():
    """fourth-rank part of the shifts: the cos 4 theta part of f(|x + s e|) summed over four links is s^4/192 r^4 (d/dr/r)^4 f + O(s^6), times 4"""
    f = lambda r: np.exp(-((r - 6.0) ** 2) / 8)  # noqa: E731
    r, th = 6.5, np.arange(64) * 2 * np.pi / 64
    x = np.array([r * np.cos(th), r * np.sin(th)])
    import sympy as sp

    q = sp.symbols("q", positive=True)
    g = sp.exp(-((q - 6) ** 2) / 8)
    for _ in range(4):
        g = sp.diff(g, q) / q
    exact = float((q**4 * g).subs(q, r))
    v = []
    for s in (0.4, 0.2):
        u = sum(f(np.hypot(x[0] + s * a, x[1] + s * b)) for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1)))
        v.append(2 * np.mean(u * np.cos(4 * th)) / (4 * s**4 / 192))
    assert abs((4 * v[1] - v[0]) / 3 - exact) < 2e-3 * abs(exact)


def test_blind_drops():
    """drops run after the prediction: the theory at their radii, and the sign of the finite-size coefficient for a reversed force anisotropy"""
    rows = json.load(open(ROOT / "data/closure/blind_drops.json"))["rows"]
    d = np.array([[r["Lambda"], r["R"], r["a4"], r["theory"]["a4"] + r["shift"]] for r in rows])
    slow = d[:, 0] < 0.5
    assert np.sqrt(((d[slow, 2] - d[slow, 3]) ** 2).mean()) < 1.5e-5
    for lam in (0.125, 0.25):
        v = np.array([(r["R"], r["a4"] * r["R"]) for r in rows if r["model"] == "m2" and r["Lambda"] == lam and r["Rt"] <= 40])
        assert np.polyfit(v[:, 0], v[:, 1], 1)[1] < -0.015
