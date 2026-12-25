"""Zero of the size-independent anisotropy from the equation of state (theory/zero_formula.py) and the force stencils."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
from flat1d import force_stencil  # noqa: E402
from zero_formula import formula  # noqa: E402


def test_stencils():
    axis = {}
    for n in ("6", "6p", "8", "8p", "e1.2"):
        st = force_stencil(n)
        m = lambda a, b: 3 * sum(w * e[0] ** a * e[1] ** b for e, w in st)  # noqa: E731, B023
        assert abs(m(2, 0) - 1) < 1e-13 and abs(m(4, 0) - 3 * m(2, 2)) < 1e-13 and abs(m(6, 0) - 5 * m(4, 2)) < 1e-12  # isotropic to sixth order
        axis[n] = [sum(w for e, w in st if e[0] == k) for k in (1, 2)]
    assert np.allclose(axis["6"], axis["6p"], atol=1e-15) and np.allclose(axis["8"], axis["8p"], atol=1e-15)  # same axis-normal force


def test_formula():
    vir = json.load(open(ROOT / "data/closure/virial_tension.json"))
    for G, K in ((-5.0, -0.290), (-5.5, -0.254), (-5.8, -0.235)):
        f = formula(G)
        assert abs(f["sigma"] / vir[f"G{G}"]["sigma"] - 1) < 0.01 and abs(f["K_Lambda"] / K - 1) < 0.06
    assert abs(formula(-5.5)["zero"] - 0.2291) < 2e-4 and formula(-5.5, 2 / 5, 0)["zero"] == 0.1


def test_wide_interfaces():
    z = json.load(open(ROOT / "data/closure/zero_formula.json"))
    c = [(o["zero"] - o["formula"]["zero"]) * o["formula"]["width"] ** 2 for o in (z["G-4.2"], z["G-4.4"], z["G-4.6"])]
    assert np.ptp(c) < 0.02 and abs(np.mean(c) + 0.45) < 0.01
