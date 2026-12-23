import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory"))
import exact_rest as er


def test_closed_form_matches_full_system():
    assert er.check_numeric() < 1e-12


def predicted_f5(k, lam):
    d = 1j * er.E @ k

    def mom(n):
        return (er.W * d**n) @ er.E

    g, lap = 1j * k, -(k @ k)
    return g / 3 - mom(3) / 12 + lam / 36 * g * lap**2 - (lam - 0.1) / 12 * mom(5)


def test_fifth_order_expansion_residual_is_seventh_order():
    direction = np.array([np.cos(0.3), np.sin(0.3)])
    for lam in (0.04, 0.1, 0.25, 1.0):
        res = [
            np.abs(
                er.force_closed_form(e * direction, lam)
                - predicted_f5(e * direction, lam)
            ).max()
            for e in (0.04, 0.02)
        ]
        assert abs(np.log2(res[0] / res[1]) - 7) < 0.2


def test_lambda_only():
    k = np.array([0.5, 0.2])
    ref = er.force_bruteforce(k, 1.0, 1.25)  # Lambda = 0.375
    for tp in (0.7, 1.5, 3.0):
        tm = 0.5 + 0.375 / (tp - 0.5)
        assert np.abs(er.force_bruteforce(k, tp, tm) - ref).max() < 1e-12
