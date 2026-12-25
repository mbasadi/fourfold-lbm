"""Leading order in the gradients: integral formulas for B and A1 against the differential equations, and against the full theory for a wide interface."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory"))
import closed_form as cf  # noqa: E402
from zero_formula import formula  # noqa: E402


def test_integrals_against_equations():
    D = [cf.Response(-5.0, R) for R in (400.0, 800.0, 1600.0, 3200.0)]
    for k in "FC":
        v = [d.solve(k) for d in D]
        c = np.polyfit([1 / x["R"] for x in v], [x["a4"] for x in v], 3)[::-1]
        e = cf.explicit(-5.0, k)
        assert abs(e["B"] / c[0] - 1) < 1e-4 and abs(e["A1"] / c[1] - 1) < 2e-3


def test_leading_order_is_the_limit_of_wide_interfaces():
    import round_drop as rd

    gap = []
    for g, rl, rv, w, h in ((-5.0, 1.888, 0.119, 3.3, 0.25), (-4.4, 1.373, 0.268, 6.5, 0.5)):
        W = formula(g)["width"]
        d = rd.Drop(0.25, g=g, rmax=5 * 12 * W, h=h, nchi=20).base(12 * W, rl, rv, w)
        lo = cf.Response(g, d.Rd + 0.6)
        lo = cf.Response(g, d.Rd + 0.6 + d.Rd - lo.Re)
        full, lead = d.fourfold(0, 1)["a4"], 0.15 * lo.solve("C")["a4"]
        gap.append((1 - lead / full) * W**2)
    assert all(2 < x < 5 for x in gap)  # relative gap c/W^2 with c of order one
