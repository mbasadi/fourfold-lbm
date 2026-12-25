"""Distance d(theta) from the equimolar surface to the iso-density contour that measures the drop shape, on flat interfaces.

The drop shape is measured (analysis/an.py: measure) as the iso-density contour at the level whose enclosed area equals the
equimolar area, found with a cubic spline of the lattice field. On a flat interface of normal theta this contour lies at a
distance d(theta) from the equimolar surface, which depends on orientation through the discrete profile and through the
interpolation. Proposition 3 is about the equimolar surface, so a4 of the contour exceeds its prediction by d4/R.

The flat states are those of a drop (theory/curved_closed.py, slow flow): continuous orientation, closure flux J(theta), liquid
velocity V0 sin 4theta, no shear in either bulk. d is also computed without flux ("static"): the flux changes d4 by up to
0.002. For each orientation the profile rho(phi) is evaluated at the nodes of a square lattice patch, phi = n.x + s, the contour is
located on lines along the normal from many starting points and offsets s, and the equimolar position follows from the
plateaus 10-16 lattice units away. Level: the one with zero mean distance over theta. d4: cubic spline in theta, cos 4theta part.
Usage: contour_offset.py [LAMBDA ...] -> data/closure/contour_offset.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, spline_filter

import curved
from o1_outer import amp_c, ext_even, g

D = Path(__file__).resolve().parents[1] / "data/closure"
SLOW, LEVELS, M, NOFF, NLINES = 30.0, np.linspace(0.8, 1.6, 17), 52, 24, 100


def distances(cv, fs, r, seed=0):
    """Mean distance contour - equimolar surface at each level, positive toward the vapor, for interface 1 of the slab."""
    z1 = cv.ze1(fs, r)
    zz = (fs.z - z1 + fs.L / 2) % fs.L - fs.L / 2
    rl, rv = r[(zz > -16) & (zz < -10)].mean(), r[(zz > 10) & (zz < 16)].mean()
    over = 16  # trigonometric interpolation of the profile on a fine grid, then a cubic spline
    F, n = np.fft.rfft(r), fs.n
    fine = np.fft.irfft(F, n * over) * over
    x = np.arange(n * over) * fs.h / over
    prof = CubicSpline(np.append(x, fs.L), np.append(fine, fine[0]), bc_type="periodic")
    t = np.linspace(-14, 14, 28001)
    v = prof(np.mod(z1 + t, fs.L))
    ze = z1 - 14 + (np.trapezoid(v, t) - 28 * rv) / (rl - rv)
    nh, th = fs.nh, fs.th
    y, xx = np.mgrid[0:M, 0:M] - M // 2
    rng, out = np.random.default_rng(seed), []
    for i in range(NOFF):  # evenly spaced offsets of the lattice nodes from the interface, NLINES lines each
        s = i / NOFF
        coef = spline_filter(prof(np.mod(ze + nh[0] * xx + nh[1] * y + s, fs.L)), order=3, mode="nearest")
        u = rng.uniform(-8, 8, (NLINES, 1))
        lo, hi = np.full((NLINES, len(LEVELS)), -5.0), np.full((NLINES, len(LEVELS)), 5.0)
        for _ in range(45):
            m = 0.5 * (lo + hi)
            w = map_coordinates(coef, [M // 2 + m * nh[1] + u * th[1], M // 2 + m * nh[0] + u * th[0]], order=3, mode="nearest", prefilter=False)
            lo, hi = np.where(w > LEVELS, m, lo), np.where(w > LEVELS, hi, m)
        out.append((0.5 * (lo + hi) + s).mean(0))
    out = np.array(out)
    return out.mean(0), out.std(0) / np.sqrt(NOFF)


def d4_of(th, d):
    e = [ext_even(th, d[:, j]) for j in range(len(LEVELS))]
    mean = np.array([np.trapezoid(v, g) / (np.pi / 4) for v in e])
    level = float(np.interp(0.0, mean[::-1], LEVELS[::-1]))
    return level, float(np.interp(level, LEVELS, [amp_c(v) for v in e]))


if __name__ == "__main__":
    out = []
    for lam in map(float, sys.argv[1:] or ("0.125", "0.1667", "0.25", "0.35")):
        o = json.load(open(D / f"curved_closed_{lam}.json"))
        th, res = np.array([r["theta"] for r in o["rows"]]), dict(static=[], flow=[])
        for t, J in zip(th, o["J"]):
            for key, j, v in (("static", 0.0, 0.0), ("flow", J, o["V0"] * np.sin(4 * t) / SLOW)):
                cv = curved.Curved(t, lam, q=2 * lam / SLOW)
                cv.fam3 = True
                fs, r, JJ, err = cv.member2(t, Jn0=j, Ul=v)
                assert err < 1e-10, err
                res[key].append(distances(cv, fs, r))
        d = {k: np.array([x[0] for x in v]) for k, v in res.items()}
        (l0, a0), (l1, a1) = d4_of(th, d["static"]), d4_of(th, d["flow"])
        se = max(x[1].max() for v in res.values() for x in v)
        print(f"Lambda {lam}: static level {l0:.4f} d4 {a0:+.5f}; with flux level {l1:.4f} d4 {a1:+.5f}; scatter of the mean over lines {se:.1e}", flush=True)
        out.append(dict(Lambda=lam, theta=th.tolist(), levels=LEVELS.tolist(), d=d["flow"].tolist(), d_static=d["static"].tolist(), level=l1, d4=a1, level_static=l0, d4_static=a0))
    json.dump(out, open(D / "contour_offset.json", "w"), indent=1)
