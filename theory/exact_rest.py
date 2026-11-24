"""Closed form of the exact rest condition for D2Q9 BGK/TRT with Guo forcing.

Claim: a steady state with zero velocity exists iff
    sum_i w_i e_i [3 e_i.F - 2 T_i rho] / (1 - 4 Lambda T_i^2) = 0,  T_i = tanh(D_i/2), D_i = e_i.grad,
with Lambda = (tau+ - 1/2)(tau- - 1/2) (BGK: (tau - 1/2)^2).
Checked here against the brute-force Fourier solution of the full 9-population system,
then expanded in gradients. A rest state also needs the mass condition (manuscript Prop. 1;
steady_symbolic.py and steady_check.py).
"""

import numpy as np
import sympy as sp

E = np.array(
    [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)],
    float,
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]


def force_bruteforce(k, tp, tm):
    """Force that holds rho = exp(i k.x) at rest: full TRT system, inverted in Fourier space."""
    wp, wm = 1 / tp, 1 / tm
    shift = np.diag(np.exp(1j * E @ k))
    perm = np.eye(9)[OPP]
    sym, anti = (np.eye(9) + perm) / 2, (np.eye(9) - perm) / 2
    minv = np.linalg.inv(shift - (np.eye(9) - wp * sym - wm * anti))
    b = minv @ (wp * W)
    g = minv @ ((1 - wm / 2) * 3 * W[:, None] * E)
    return -np.linalg.solve(E.T @ g + np.eye(2) / 2, E.T @ b)


def force_closed_form(k, lam):
    t = np.tanh(1j * (E @ k) / 2)
    den = 1 - 4 * lam * t**2
    a = 3 * np.einsum("i,ia,ib->ab", W / den, E, E)
    rhs = (W * 2 * t / den) @ E
    return np.linalg.solve(a, rhs)


def check_numeric():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        k = rng.uniform(-1.2, 1.2, 2)
        tp = rng.uniform(0.55, 3.0)
        lam = rng.uniform(0.01, 2.0)
        tm = 0.5 + lam / (tp - 0.5)
        f1, f2 = force_bruteforce(k, tp, tm), force_closed_form(k, lam)
        worst = max(worst, np.abs(f1 - f2).max() / np.abs(f1).max())
    return worst


def series(order=7):
    """Gradient expansion of the closed form along one direction: the coefficient of D^n
    in 2T/(1-4 Lambda T^2) and in 1/(1-4 Lambda T^2)."""
    d, lam = sp.symbols("D Lambda")
    t = sp.tanh(d / 2)
    rho_part = sp.series(2 * t / (1 - 4 * lam * t**2), d, 0, order + 1).removeO()
    f_part = sp.series(1 / (1 - 4 * lam * t**2), d, 0, order + 1).removeO()
    return {
        "rho": [sp.factor(rho_part.coeff(d, n)) for n in range(order + 1)],
        "force": [sp.factor(f_part.coeff(d, n)) for n in range(order + 1)],
    }


if __name__ == "__main__":
    print(
        f"closed form vs brute force, 200 random (k, tau+, Lambda): max rel. difference {check_numeric():.1e}"
    )
    s = series()
    for key, cs in s.items():
        print(key, [str(c) for c in cs])
