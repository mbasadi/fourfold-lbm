"""Closure of the size-independent anisotropy B from flat-interface states only.

Chain (notes/plan.md, mechanism part 3):
  1. Static flat states: liquid plateau rho*(theta) of each non-axis orientation (narrow band, averaged
     over lattice offsets) and the axis band [rho_lo, rho_hi] (static for any offset in it).
  2. Kinetic relation (theory/fan1d.py): rho_l = rho*(theta) + J / K(theta), J = j/q the reduced
     outward mass flux through a stationary interface.
  3. On a large drop the bulk liquid state rho_l0 is common to all orientations at O(1), so
     J(theta) = K(theta) (rho_l0 - rho*(theta)); rho_l0 follows from zero net flux (mean over theta).
     The axis carries no flux while rho_l0 lies in its band.
     Outside the band the axis carries flux K_axis (rho_l0 - band edge), K_axis from the nearest
     vicinal orientation.
  4. Outer Stokes flow + layer jump conditions (excess shear P = 0 for a flat steady interface):
     B = -nu m4 / sigma = -(Lambda/3) J4 / sigma, J4 the cos 4theta amplitude of J(theta).
Usage: closure_predict.py out.json Lambda [Lambda ...] [--variant G-5.0 --sigma 0.03]
"""

import json
import sys

import numpy as np

from fan1d import FanSlab
from flat1d import Flat

ORIENT = [(6, 1), (4, 1), (3, 1), (2, 1), (3, 2), (4, 3), (1, 1)]
SIGMA = 0.059


VARIANTS = {
    "G-5.5": dict(g=-5.5, rho_l=2.2469301651685667, rho_v=0.055759661281720184, stencil="0"),
    "G-5.0": dict(g=-5.0, rho_l=1.888335, rho_v=0.119346, stencil="0"),
    "G-5.8": dict(g=-5.8, rho_l=2.449582, rho_v=0.031463, stencil="0"),
    "stencil6": dict(g=-5.5, rho_l=2.2469301651685667, rho_v=0.055759661281720184, stencil="6"),
    "stencil8": dict(g=-5.5, rho_l=2.2469301651685667, rho_v=0.055759661281720184, stencil="8"),
}
KW = VARIANTS["G-5.5"]


def static_rho(normal, lam, n_phys=48, shifts=(0.0, 0.25, 0.5, 0.75)):
    k = np.sqrt((np.array(normal) ** 2).sum())
    n = int(round(n_phys * k))
    vals = []
    for s in shifts:
        fl = Flat(normal, n, lam, **KW)
        r, J, e = fl.solve(fl.initial(shift=s))
        if e < 1e-10:
            vals.append(r[n // 2])
    return float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))


def kinetic_K(normal, lam, depth=(8.0, 12.0)):
    best = None
    for n_phys in (96, 80, 112, 64):
        for Jn in (1e-3, 3e-4):
            K, err = _kinetic_K(normal, lam, n_phys, Jn, depth)
            if err < 1e-10:
                return K, err
            best = (K, err)
        break
    K, err, _ = kinetic_K_lsq(normal, lam, depth=depth)
    if err < 1e-10:
        return K, err
    return best


def kinetic_K_lsq(normal, lam, n_phys=96, Jn=2e-4, depth=(8.0, 12.0), mass_shift=0.0):
    """Kinetic coefficient by least squares (works where hybr stalls: axis and diagonal, whose static
    states form bands). mass_shift (fraction of one lattice period) selects the offset."""
    from scipy.optimize import least_squares

    k = np.sqrt((np.array(normal) ** 2).sum())
    n = int(round(n_phys * k))
    fs = FanSlab(normal, n, lam, **KW)
    fs.A = 0.0
    r_s, J_s, _ = Flat.solve(fs, fs.initial())
    if mass_shift:
        m0 = r_s.sum() + mass_shift * 2 * (KW["rho_l"] - KW["rho_v"])
        r_s, J_s, _ = Flat.solve(fs, r_s, J_s, mass=m0)
    c1, _ = fs.interfaces(r_s)
    fs.pin = (c1, r_s[c1])
    fs.Jn = Jn
    mass = r_s.sum()
    x0 = np.concatenate([r_s, J_s.ravel(), [0.0]])
    sol = least_squares(lambda x: fs.residual_full(x, mass), x0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
    x = sol.x
    err = np.abs(fs.residual_full(x, mass)).max()
    r, J = x[:n], x[n:-1].reshape(fs.d, n)
    c1, c2 = fs.interfaces(r)
    l1 = fs.plateau(r, J, c1, -1, depth)[0]
    l2 = fs.plateau(r, J, c2 + 1, +1, depth)[0]
    return 2 * Jn / (l1 - l2), err, float(r_s[n // 2])


def _kinetic_K(normal, lam, n_phys, Jn, depth):
    k = np.sqrt((np.array(normal) ** 2).sum())
    n = int(round(n_phys * k))
    fs = FanSlab(normal, n, lam, **KW)
    fs.A = 0.0
    r_s, J_s, _ = Flat.solve(fs, fs.initial())
    c1, _ = fs.interfaces(r_s)
    fs.pin = (c1, r_s[c1])
    r, J, A, err = fs.solve_flux(r_s, J_s, 0.0, r_s.sum(), Jn)
    c1, c2 = fs.interfaces(r)
    l1 = fs.plateau(r, J, c1, -1, depth)[0]
    l2 = fs.plateau(r, J, c2 + 1, +1, depth)[0]
    invK = (l1 - l2) / (2 * Jn)
    return 1 / invK, err


def axis_band_scan(lam=0.25, n=48, steps=48):
    """Liquid plateaus of the static axis states over one lattice period of interface positions."""
    fl = Flat((1, 0), n, lam, **KW)
    r, J, res = fl.solve()
    m0 = r.sum()
    dm = 2 * (KW["rho_l"] - KW["rho_v"])
    vals = []
    for t in np.linspace(0, 1, steps + 1):
        r, J, res = fl.solve(r0=r, J0=J, mass=m0 + t * dm)
        if res < 1e-10:
            vals.append(r[n // 2])
    return min(vals), max(vals)


def axis_offset_average(lam, n=48, steps=48):
    """Axis plateau averaged over interface positions (offsets) uniformly in one lattice period."""
    fl = Flat((1, 0), n, lam, **KW)
    r, J, res = fl.solve()
    m0 = r.sum()
    dm = 2 * (KW["rho_l"] - KW["rho_v"])
    vals = []
    for t in np.linspace(0, 1, steps, endpoint=False):
        r, J, res = fl.solve(r0=r, J0=J, mass=m0 + t * dm)
        if res < 1e-10:
            vals.append(r[n // 2])
    return float(np.mean(vals)), len(vals)


def axis_band(path="../data/bands.json"):
    d = json.load(open(path))
    vals = [e["rho_l"] for k, v in d.items() if k.startswith("10_") for e in v if e.get("ok")]
    return min(vals), max(vals)


def predict(lam, lo, hi):
    th, rs, Ks = [], [], []
    for nv in ORIENT:
        r_mean, r_min, r_max = static_rho(nv, lam)
        K, err = kinetic_K(nv, lam)
        th.append(np.arctan2(nv[1], nv[0]))
        rs.append(r_mean)
        Ks.append(K)
        print(f"  {nv}: rho* {r_mean:.6f} [{r_min:.6f}, {r_max:.6f}]  K {K:+.4f}  (err {err:.0e})", flush=True)
    th, rs, Ks = np.array(th), np.array(rs), np.array(Ks)
    # orientations whose flux solve failed (the diagonal, which has a band of its own): K from a
    # quadratic fit in theta of the others (K varies by a few percent only)
    bad = ~np.isfinite(Ks) | (np.abs(Ks) > 100)
    if bad.any():
        c = np.polyfit(th[~bad], Ks[~bad], 2)
        Ks[bad] = np.polyval(c, th[bad])
        print(f"  K extrapolated at {[ORIENT[i] for i in np.where(bad)[0]]}: {Ks[bad]}")
    # J(theta) on [0, pi/4]: axis point (0) plus the non-axis samples; harmonic fit
    # J = a0 + a4 cos 4theta + a8 cos 8theta, with rho_l0 chosen so that a0 = 0.
    tt = np.concatenate([[0.0], th])
    X = np.column_stack([np.ones_like(tt), np.cos(4 * tt), np.cos(8 * tt)])
    pinv = np.linalg.pinv(X)

    def coeffs(rho0, axis_K=None):
        J = Ks * (rho0 - rs)
        Jax = 0.0
        if axis_K is not None:
            if rho0 > hi:
                Jax = axis_K * (rho0 - hi)
            elif rho0 < lo:
                Jax = axis_K * (rho0 - lo)
        return pinv @ np.concatenate([[Jax], J]), np.concatenate([[Jax], J])

    # Outside its band the axis carries flux with the kinetic coefficient of the nearest vicinal
    # orientation, measured from the band edge. a0(rho0) is piecewise linear: bracket and solve.
    from scipy.optimize import brentq

    axK = Ks[0]
    rho0 = brentq(lambda x: coeffs(x, axK)[0][0], rs.min() - 0.02, rs.max() + 0.02, xtol=1e-12)
    c, J = coeffs(rho0, axK)
    in_band = lo <= rho0 <= hi
    B = -(lam / 3) * c[1] / SIGMA_V
    return dict(Lambda=lam, theta=th.tolist(), rho_star=rs.tolist(), K=Ks.tolist(), rho_l0=rho0,
                axis_in_band=bool(in_band), J=J.tolist(), a4=c[1], a8=c[2], B_pred=B)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("lams", type=float, nargs="+")
    ap.add_argument("--variant", default="G-5.5")
    ap.add_argument("--sigma", type=float, default=SIGMA)
    a = ap.parse_args()
    KW = VARIANTS[a.variant]
    SIGMA_V = a.sigma
    out = a.out
    lo, hi = axis_band_scan()
    print(f"axis band rho_l [{lo:.6f}, {hi:.6f}]")
    res = []
    for lam in a.lams:
        print(f"Lambda = {lam}", flush=True)
        p = predict(lam, lo, hi)
        p["variant"], p["sigma"], p["axis_band"] = a.variant, SIGMA_V, [lo, hi]
        res.append(p)
        print(f"  rho_l0 {p['rho_l0']:.6f} (axis in band: {p['axis_in_band']})  J4 {p['a4']:+.3e}  B_pred {p['B_pred']:+.3e}", flush=True)
        json.dump(res, open(out, "w"), indent=1)
