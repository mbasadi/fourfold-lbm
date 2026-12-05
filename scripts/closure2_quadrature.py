"""Quadrature error of the fourteen-orientation projection of the closure flux (Sec. VII C).
The closure evaluates J(theta) = K (rho_l0 - rho*) on 14 rational orientations (axis offset-averaged), interpolates
linearly in theta and projects on cos 4theta with zero mean flux (theory/closure2.py). Here the same data are
projected with (i) linear interpolation (the paper's value), (ii) monotone cubic (PCHIP) interpolation, (iii) a
periodic-even cubic spline, and (iv)-(v) linear interpolation on the two halves of the orientation set (every other
non-axis orientation dropped). The spread of (i)-(iii) is the interpolation error; (iv)-(v) show how fast the
projection converges with the number of orientations.
-> data/closure/closure2_quadrature.json"""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import brentq

D = Path(__file__).resolve().parents[1] / "data/closure"
SIGMA = {"G-5.0": 0.0334 / 0.9277, "G-5.5": 0.0636, "G-5.8": 0.076 / 0.9277, "stencil6": 0.065 / 0.9277, "stencil8": 0.078 / 0.9277}
GRID = np.linspace(0, np.pi / 4, 8001)


def project(th, rs, K, kind):
    def J_of(r0):
        y = K * (r0 - rs)
        if kind == "linear":
            return np.interp(GRID, th, y)
        if kind == "pchip":
            return PchipInterpolator(th, y)(GRID)
        # even about 0 and pi/4 (J is even in theta and in pi/2 - theta): clamped zero slope at both ends
        return CubicSpline(th, y, bc_type=((1, 0.0), (1, 0.0)))(GRID)
    a0 = lambda r0: np.trapezoid(J_of(r0), GRID)  # noqa: E731
    r0 = brentq(a0, rs.min() - 0.05, rs.max() + 0.05, xtol=1e-14)
    return np.trapezoid(J_of(r0) * np.cos(4 * GRID), GRID) * 8 / np.pi


out = {}
for var, sig in SIGMA.items():
    rows = [json.loads(s) for s in open(D / f"orient_{var}.jsonl")]
    out[var] = []
    for lam in sorted({r["Lambda"] for r in rows}):
        rr = {tuple(r["normal"]): r for r in rows if r["Lambda"] == lam}
        if (1, 0) not in rr or len(rr) < 14:
            continue
        rr = sorted(rr.values(), key=lambda r: r["theta"])
        th = np.array([r["theta"] for r in rr]); rs = np.array([r["rho_star"] for r in rr]); K = np.array([r["K"] for r in rr])
        res = {k: project(th, rs, K, k) for k in ("linear", "pchip", "spline")}
        idx = np.arange(len(th))
        for h, keep in (("half_a", (idx == 0) | (idx == len(th) - 1) | (idx % 2 == 1)), ("half_b", (idx == 0) | (idx == len(th) - 1) | (idx % 2 == 0))):
            res[h] = project(th[keep], rs[keep], K[keep], "linear")
        q = 1 / (1 / 1.0 - 0.5)  # tau_+ = 1 -> nu = 1/6; B = -(Lambda/3) J4/sigma with J4 the reduced flux
        B = {k: -(lam / 3) * v / sig for k, v in res.items()}
        interp_spread = max(B["linear"], B["pchip"], B["spline"]) - min(B["linear"], B["pchip"], B["spline"])
        half_spread = abs(B["half_a"] - B["half_b"])
        out[var].append(dict(Lambda=lam, B=B, interp_spread=interp_spread, half_spread=half_spread))
        print(f"{var:9s} L {lam:.4f}  B lin {B['linear']*1e4:+7.2f}  pchip {B['pchip']*1e4:+7.2f}  spline {B['spline']*1e4:+7.2f}"
              f"  halves {B['half_a']*1e4:+7.2f} {B['half_b']*1e4:+7.2f}   (x1e-4)  interp spread {interp_spread*1e4:.2f}  half spread {half_spread*1e4:.2f}")
json.dump(out, open(D / "closure2_quadrature.json", "w"), indent=1)
allint = [r["interp_spread"] for v in out.values() for r in v]
allhalf = [r["half_spread"] for v in out.values() for r in v]
print(f"max interpolation spread {max(allint)*1e4:.2f}e-4, median {np.median(allint)*1e4:.2f}e-4; max half-set spread {max(allhalf)*1e4:.2f}e-4")
