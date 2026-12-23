"""Static displacement of the measured contour from the equimolar surface, by orientation.

The drop shape is measured (analysis/an.py: measure) as the iso-density contour at the level whose enclosed area
equals the equimolar area, found with a cubic spline of the lattice field. On a flat interface of normal theta the
iso-contour at level l sits a distance delta_l(theta) from the equimolar surface, and delta depends on orientation
through the discrete profile and through the interpolation. A drop of radius R then carries a fourfold contour
modulation delta_4 independent of R, i.e. a contribution A_static = delta_4 to a4 R = A + B R.

For each orientation: static slab (theory/flat1d.Flat) at several lattice offsets (mass shifts), rebuilt as an
N x N periodic lattice field, contour crossings along the normal from many transverse starting points
(cubic spline, as in the drop measurement), delta = (W_l - W_eq)/2.
Usage: contour_offset.py LAMBDA [LAMBDA ...]   (writes data/closure/contour_offset.json)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
import closure_predict as cp  # noqa: E402
from closure2 import ORIENT_FULL  # noqa: E402
from flat1d import Flat  # noqa: E402

LEVELS = np.linspace(0.3, 1.9, 33)


def slab(normal, lam, f, n_phys=40):
    k = np.hypot(*normal)
    n = int(round(n_phys * k))
    fl = Flat(normal, n, lam, **cp.KW)
    r0 = fl.initial()
    r, J, e = fl.solve(r0)
    if f:
        m = r.sum() + f * 2 * (cp.KW["rho_l"] - cp.KW["rho_v"])
        r, J, e = fl.solve(r, J, mass=m)
    return r, n, k, e


def widths(normal, r, n, k, nstart=24, seed=0):
    a, b = normal
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    F = r[np.mod(a * x + b * y, n)]
    coef = spline_filter(F, order=3, mode="grid-wrap")
    nh = np.array([a, b]) / k
    P = n / k  # profile period along the normal
    t = np.linspace(0, P, int(P * 40), endpoint=False)
    rng = np.random.default_rng(seed)
    out = []
    centre_t = (np.argmax(r) / k)  # any point in the liquid: start rays there so the liquid is in one piece
    for _ in range(nstart):
        p0 = rng.uniform(0, n, 2)
        # move p0 along the normal so that the ray starts deep in the vapor: index of p0
        idx0 = (a * p0[0] + b * p0[1]) / k  # normal coordinate of p0
        shift = (centre_t + P / 2) - idx0
        tt = t + shift
        xs, ys = p0[0] + tt * nh[0], p0[1] + tt * nh[1]
        v = map_coordinates(coef, [np.mod(ys, n), np.mod(xs, n)], order=3, mode="grid-wrap", prefilter=False)
        row = []
        for lv in LEVELS:
            s = np.sign(v - lv)
            ii = np.where(s[:-1] != s[1:])[0]
            if len(ii) != 2:
                row.append(np.nan)
                continue
            cr = []
            for i in ii:
                # refine with the spline between samples
                g = lambda u: float(map_coordinates(coef, [[np.mod(p0[1] + (tt[i] + u) * nh[1], n)],  # noqa: E731
                                                           [np.mod(p0[0] + (tt[i] + u) * nh[0], n)]],
                                                    order=3, mode="grid-wrap", prefilter=False)[0]) - lv
                cr.append(tt[i] + brentq(g, 0, tt[1] - tt[0], xtol=1e-12))
            row.append(cr[1] - cr[0])
        out.append(row)
    W = np.nanmean(np.array(out), axis=0)
    rl, rv = r.max(), r.min()
    Weq = P * (r.mean() - rv) / (rl - rv)
    return W, Weq


def orientation(normal, lam, offsets):
    ds = []
    for f in offsets:
        r, n, k, e = slab(normal, lam, f)
        if e > 1e-9:
            continue
        W, Weq = widths(normal, r, n, k)
        ds.append((W - Weq) / 2)
    return np.mean(ds, axis=0), len(ds)


def amp4(theta, v):
    g = np.linspace(0, np.pi / 4, 2001)
    return 2 * np.trapezoid(np.interp(g, theta, v) * np.cos(4 * g), g) / (np.pi / 4)


if __name__ == "__main__":
    res = []
    for lam in map(float, sys.argv[1:]):
        rows = []
        for nrm in [(1, 0)] + ORIENT_FULL:
            band = nrm in ((1, 0), (1, 1))
            d, cnt = orientation(nrm, lam, np.arange(8) / 8 if band else (0.0, 0.5))
            th = np.arctan2(nrm[1], nrm[0])
            rows.append((th, d))
            print(f"Lambda {lam} {nrm} theta {np.degrees(th):5.1f}  offsets {cnt}  delta(l=1.15) {np.interp(1.15, LEVELS, d):+.4f}", flush=True)
        rows.sort()
        th = np.array([x[0] for x in rows])
        D = np.array([x[1] for x in rows])  # orientations x levels
        mean = np.array([np.trapezoid(np.interp(np.linspace(0, np.pi / 4, 2001), th, D[:, j]), np.linspace(0, np.pi / 4, 2001)) / (np.pi / 4) for j in range(len(LEVELS))])
        lev0 = float(np.interp(0.0, mean[::-1], LEVELS[::-1])) if np.all(np.diff(mean) < 0) else float("nan")
        A = [amp4(th, D[:, j]) for j in range(len(LEVELS))]
        A0 = float(np.interp(lev0, LEVELS, A)) if np.isfinite(lev0) else float("nan")
        print(f"Lambda {lam}: level with zero mean displacement {lev0:.4f}; A_static there {A0:+.4f}")
        print("   level  mean delta  A_static(cos4)")
        for j in range(0, len(LEVELS), 4):
            print(f"   {LEVELS[j]:.2f}  {mean[j]:+.4f}  {A[j]:+.4f}")
        res.append(dict(Lambda=lam, levels=LEVELS.tolist(), theta=th.tolist(), delta=D.tolist(), mean=mean.tolist(), A=A, level0=lev0, A_level0=A0))
    out = ROOT / "data/closure/contour_offset.json"
    old = json.load(open(out)) if out.exists() else []
    old = [o for o in old if all(abs(o["Lambda"] - r["Lambda"]) > 1e-6 for r in res)] + res
    json.dump(old, open(out, "w"), indent=1)
