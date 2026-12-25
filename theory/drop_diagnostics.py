"""Fourfold structure of a steady 2D drop: shape, bulk pressure, mass flux through the interface,
and tangential flow. Used to identify the mechanism of the size-independent anisotropy B.

For each radius r around the drop centre (from analysis/an.py) we sample, on 720 rays,
  p = rho/3 + G psi^2/6         (bulk equation of state; meaningful away from the interface)
  j_r = rho u . r_hat           (radial mass flux)
  u_t = u . theta_hat           (tangential velocity)
and report their cos(4 theta) [or sin(4 theta)] coefficients versus r.
Usage: drop_diagnostics.py field.bin L [G]
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import an


def polar(coef, centre, r, theta):
    # coef: cubic-spline coefficients of the field, spline_filter(field, order=3, mode="grid-wrap")
    # arrays are [y, x]; centre from an.measure is (row, col)
    rows = centre[0] + r * np.sin(theta)
    cols = centre[1] + r * np.cos(theta)
    return map_coordinates(coef, [rows, cols], order=3, mode="grid-wrap", prefilter=False)


def harmonic(values, theta, n=4, kind="cos"):
    f = np.cos(n * theta) if kind == "cos" else np.sin(n * theta)
    return 2 * np.mean(values * f)


def equimolar_a4(coef, centre, R, th, step=0.05, far=14.0, near=8.0):
    """Fourfold amplitude of the equimolar surface, from the density alone (no contour): the cos 4theta part of the density,
    minus the bulk fields (r^4 inside, r^-4 outside, fitted between `near` and `far` from the interface), integrated over
    r dr across the layer and divided by (rho_in - rho_out) R^2."""
    r = R + step * (np.arange(-int(min(far, R - 2) / step), int(far / step)) + 0.5)  # R lies between two points
    rho = polar(coef, centre, r[:, None], th[None, :])
    c4 = 2 * (rho * np.cos(4 * th)).mean(1)
    i, o = r < R - near, r > R + near
    x, y = (r / R) ** 4, (r / R) ** -4.0
    bulk = np.where(r < R, (c4[i] @ x[i]) / (x[i] @ x[i]) * x, (c4[o] @ y[o]) / (y[o] @ y[o]) * y)
    return float(((c4 - bulk) * r).sum() * step / ((rho[i].mean() - rho[o].mean()) * R**2))


def analyse(path, L, G=-5.5):
    a = an.load(path, L)
    rho, ux, uy = a[0], a[1], a[2]
    m = an.measure(rho)
    c = np.array(m["centre"]) if "centre" in m else None
    if c is None:
        raise RuntimeError("an.measure returned no centre")
    R = m["Req"]
    psi = 1 - np.exp(-rho)
    p = rho / 3 + G * psi**2 / 6
    th = 2 * np.pi * np.arange(720) / 720
    crho, cjx, cjy, cvx, cvy, cp = (spline_filter(f, order=3, mode="grid-wrap") for f in (rho, rho * ux, rho * uy, ux, uy, p))
    m["a4_eq"] = equimolar_a4(crho, c, R, th)
    out = []
    for r in np.arange(2.0, min(L / 2 - 2, R + 30), 1.0):
        ct, st = np.cos(th), np.sin(th)
        rr = polar(crho, c, r, th)
        jx, jy = polar(cjx, c, r, th), polar(cjy, c, r, th)
        vx, vy = polar(cvx, c, r, th), polar(cvy, c, r, th)
        jr = jx * ct + jy * st
        ut = -vx * st + vy * ct
        pp = polar(cp, c, r, th)
        out.append(
            (
                r,
                rr.mean(),
                pp.mean(),
                harmonic(pp, th),
                harmonic(jr, th),
                harmonic(ut, th, kind="sin"),
                np.abs(jr).max(),
            )
        )
    return m, np.array(out)


if __name__ == "__main__":
    path, L = sys.argv[1], int(sys.argv[2])
    m, t = analyse(path, L)
    R = m["Req"]
    print(
        f"R = {R:.3f}  a4 = {m['a4']:+.5f}  a4R = {m['a4'] * R:+.4f}  delta4 = a4 R = {m['a4'] * R:+.4f}  -> curvature anisotropy 15 a4/R = {15 * m['a4'] / R:+.2e}"
    )
    print("   r     rho     p_mean      p4        jr4        ut4(sin)   max|jr|")
    for row in t:
        if abs(row[0] - R) < 4 or row[0] % 4 == 0:
            print(
                "  "
                + "  ".join(
                    f"{x:+.3e}" if i else f"{x:5.1f}" for i, x in enumerate(row)
                )
            )
