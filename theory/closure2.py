"""Closure of B, version 2: per-orientation flat-interface data (static plateau rho*, kinetic K) for
many rational orientations, cached; J(theta) interpolated linearly in theta on [0, pi/4] (axis value
from the band rule) and projected exactly: a0 = (4/pi) int J, a4 = (8/pi) int J cos 4theta.
B_flux = -(Lambda/3) a4 / sigma.
Usage:
  closure2.py data VARIANT LAMBDA a,b [a,b ...]    -> appends per-orientation rows to data/closure/orient_<VARIANT>.jsonl
  closure2.py predict VARIANT SIGMA                -> predictions for all Lambda in the cache
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closure_predict as cp  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "closure"
ORIENT_FULL = [(10, 1), (8, 1), (6, 1), (5, 1), (4, 1), (3, 1), (5, 2), (2, 1), (5, 3), (3, 2), (4, 3), (5, 4), (1, 1)]


def axis_row(variant, lam, shifts=8):
    """Axis: static plateau averaged over lattice offsets (vicinal interfaces sample all offsets), and the
    kinetic coefficient (least squares; the same at every offset to ~1%)."""
    cp.KW = cp.VARIANTS[variant]
    rs, Ks = [], []
    for i in range(shifts):
        K, err, r = cp.kinetic_K_lsq((1, 0), lam, mass_shift=i / shifts)
        if err < 1e-10:
            rs.append(r)
            Ks.append(K)
    return dict(variant=variant, Lambda=lam, normal=[1, 0], theta=0.0, rho_star=float(np.mean(rs)),
                rho_star_range=[float(np.min(rs)), float(np.max(rs))], K=float(np.mean(Ks)), err=0.0, n_offsets=len(rs))


def orient_rows(variant, lam, normals):
    cp.KW = cp.VARIANTS[variant]
    rows = []
    for nv in normals:
        if tuple(nv) == (1, 0):
            rows.append(axis_row(variant, lam))
            continue
        r_mean, r_min, r_max = cp.static_rho(nv, lam, n_phys=48)
        try:
            K, err = cp.kinetic_K(nv, lam) if tuple(nv) != (1, 1) else cp.kinetic_K_lsq(nv, lam)[:2]
        except Exception:
            K, err = float("nan"), 1.0
        rows.append(dict(variant=variant, Lambda=lam, normal=list(nv), theta=float(np.arctan2(nv[1], nv[0])),
                         rho_star=r_mean, rho_star_range=[r_min, r_max], K=float(K), err=float(err)))
    return rows


def band(variant):
    cp.KW = cp.VARIANTS[variant]
    return cp.axis_band_scan()


def predict(rows, lo, hi, lam, sigma):
    rows = sorted(rows, key=lambda r: r["theta"])
    if rows[0]["normal"] == [1, 0]:  # axis computed as an ordinary sample (offset-averaged)
        th = np.array([r["theta"] for r in rows])
        rs = np.array([r["rho_star"] for r in rows])
        K = np.array([r["K"] for r in rows])
        grid = np.linspace(0, np.pi / 4, 4001)
        Jg = lambda rho0: np.interp(grid, th, K * (rho0 - rs))  # noqa: E731
        rho0 = brentq(lambda x: np.trapezoid(Jg(x), grid), rs.min() - 0.05, rs.max() + 0.05, xtol=1e-13)
        a4 = np.trapezoid(Jg(rho0) * np.cos(4 * grid), grid) * 8 / np.pi
        return dict(Lambda=lam, rho_l0=rho0, axis_in_band=bool(lo <= rho0 <= hi), J4=a4, B_flux=-(lam / 3) * a4 / sigma, axis="offset-averaged")
    th = np.array([r["theta"] for r in rows])
    rs = np.array([r["rho_star"] for r in rows])
    K = np.array([r["K"] if (r["err"] < 1e-10 and abs(r["K"]) < 100) else np.nan for r in rows])
    good = np.isfinite(K)
    K[~good] = np.interp(th[~good], th[good], K[good])
    axK = K[0]
    tt = np.concatenate([[0.0], th])
    grid = np.linspace(0, np.pi / 4, 4001)

    def J_of(rho0):
        Jax = 0.0
        if rho0 > hi:
            Jax = axK * (rho0 - hi)
        elif rho0 < lo:
            Jax = axK * (rho0 - lo)
        return np.interp(grid, tt, np.concatenate([[Jax], K * (rho0 - rs)]))

    a0 = lambda rho0: np.trapezoid(J_of(rho0), grid) * 4 / np.pi  # noqa: E731
    rho0 = brentq(a0, rs.min() - 0.05, rs.max() + 0.05, xtol=1e-13)
    J = J_of(rho0)
    a4 = np.trapezoid(J * np.cos(4 * grid), grid) * 8 / np.pi
    return dict(Lambda=lam, rho_l0=rho0, axis_in_band=bool(lo <= rho0 <= hi), J4=a4, B_flux=-(lam / 3) * a4 / sigma)


if __name__ == "__main__":
    if sys.argv[1] == "data":
        variant, lam = sys.argv[2], float(sys.argv[3])
        normals = [tuple(int(x) for x in s.split(",")) for s in sys.argv[4:]]
        rows = orient_rows(variant, lam, normals)
        with open(OUT / f"orient_{variant}.jsonl", "a") as fp:
            for r in rows:
                fp.write(json.dumps(r) + "\n")
                print(r, flush=True)
    elif sys.argv[1] == "band":
        variant = sys.argv[2]
        lo, hi = band(variant)
        json.dump(dict(variant=variant, lo=lo, hi=hi), open(OUT / f"band_{variant}.json", "w"))
        print(lo, hi)
    else:
        variant, sigma = sys.argv[2], float(sys.argv[3])
        allrows = [json.loads(line) for line in open(OUT / f"orient_{variant}.jsonl")]
        b = json.load(open(OUT / f"band_{variant}.json"))
        res = []
        for lam in sorted({r["Lambda"] for r in allrows}):
            rows = {tuple(r["normal"]): r for r in allrows if r["Lambda"] == lam}
            p = predict(list(rows.values()), b["lo"], b["hi"], lam, sigma)
            p["n_orient"] = len(rows)
            res.append(p)
            print(f"Lambda {lam:.4f}  rho_l0 {p['rho_l0']:.6f} in band {p['axis_in_band']}  J4 {p['J4']:+.3e}  B_flux {p['B_flux']:+.3e}  ({len(rows)} orientations)")
        json.dump(res, open(OUT / f"closure2_{variant}.json", "w"), indent=1)
