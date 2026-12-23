"""Normal-stress balance of the fourfold mode at the interface of a steady 2D drop.

Bulk fields in each phase are fitted with the Stokes solutions of mode 4 and extrapolated to the
interface radius R:  liquid  u_r4 = a r^3 + b r^5,  p_4 = c r^4;
                     vapor   u_r4 = a r^-3 + b r^-5, p_4 = c r^-4   (fit window next to the interface).
Balance: (p_l4 - p_v4) + 2 mu_v du_r4^v/dr - 2 mu_l du_r4^l/dr  versus  sigma * 15 a4 / R.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drop_diagnostics import analyse, polar  # noqa: F401


def fit_eval(r, y, powers, R):
    X = np.column_stack([r**p for p in powers])
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    val = sum(ci * R**p for ci, p in zip(c, powers))
    der = sum(ci * p * R ** (p - 1) for ci, p in zip(c, powers))
    return val, der


def balance(path, L, taup=1.0, sigma=0.059, win=(4, 12)):
    m, t = analyse(path, L)
    R = m["Req"]
    r, rho, p4, jr4 = t[:, 0], t[:, 1], t[:, 3], t[:, 4]
    nu = (taup - 0.5) / 3
    liq = (r >= 6) & (r <= R - win[0])
    vap = (r >= R + win[0]) & (r <= R + win[1])
    rl, rv = rho[liq].mean(), rho[vap].mean()
    ur = jr4 / rho
    _, dul = fit_eval(r[liq], ur[liq], (3, 5), R)
    pl, _ = fit_eval(r[liq], p4[liq], (4,), R)
    _, duv = fit_eval(r[vap], ur[vap], (-3, -5), R)
    pv, _ = fit_eval(r[vap], p4[vap], (-4,), R)
    lhs_p = pl - pv
    lhs_v = 2 * rv * nu * duv - 2 * rl * nu * dul
    rhs = sigma * 15 * m["a4"] / R
    return R, m["a4"], lhs_p, lhs_v, rhs


if __name__ == "__main__":
    for path, L, tp in [
        (a, int(b), float(c))
        for a, b, c in zip(sys.argv[1::3], sys.argv[2::3], sys.argv[3::3])
    ]:
        R, a4, lp, lv, rhs = balance(path, L, tp)
        print(
            f"{Path(path).name}: R={R:.2f} a4={a4:+.5f}  pressure jump {lp:+.2e}  viscous {lv:+.2e}  total {lp + lv:+.2e}   sigma*kappa4 {rhs:+.2e}"
        )
