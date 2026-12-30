"""Size-independent anisotropy from flat interfaces for a second interaction function, psi = exp(-1/rho) (Shan and Chen 1994), D2Q9 stencil.
In units of rho_0: psi = psi_0 exp(-rho_0/rho) with g has G = g psi_0^2/rho_0; the common set g = -120, psi_0 = 4, rho_0 = 200 is G = -9.6.
Same construction as theory/closure2.py: rest density rho* and resistance 1/K for nine orientations, zero net flux, projection on cos 4 theta,
B_flux = -(Lambda/3) J4/sigma, with the lattice-virial tension of the axis-normal and diagonal interfaces.
other_psi.py [G ...] -> data/closure/other_psi.json; other_psi.py check: the same code for psi = 1 - exp(-rho) at G = -5.5."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closure_predict as cp  # noqa: E402
import flat1d  # noqa: E402
from closure2 import orient_rows  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data/closure/other_psi.json"
PSI = {"sc": lambda r: 1 - np.exp(-r), "exp": lambda r: np.exp(-1 / r)}
LAMBDAS = (1 / 8, 1 / 6, 1 / 4, 1 / 2)
ORIENT = [(1, 0), (5, 1), (4, 1), (3, 1), (5, 2), (2, 1), (3, 2), (4, 3), (1, 1)]


def coexistence(name, G):
    """equal-area rule for the nearest-neighbor stencil: int (p0 - p) dpsi/psi = 0"""
    f = PSI[name]
    p = lambda r: r / 3 + G / 6 * f(r) ** 2  # noqa: E731
    r = np.linspace(0.02, 8, 200001)
    s = r[np.where(np.diff(np.sign(np.gradient(p(r), r))))[0]]

    def area(P):
        v, l = brentq(lambda x: p(x) - P, 1e-3, s[0]), brentq(lambda x: p(x) - P, s[1], 60)
        q = np.linspace(v, l, 40001)
        return np.trapezoid((P - p(q)) / f(q) * np.gradient(f(q), q), q), v, l

    lo, hi = max(p(s[1]), p(1e-3)) + 1e-9, p(s[0]) - 1e-9
    P = brentq(lambda x: area(x)[0], lo, hi)
    return area(P)[1:]


def setup(name, G):
    flat1d.psi = PSI[name]
    v, l = coexistence(name, G)
    cp.VARIANTS["other"] = dict(g=G, rho_l=l, rho_v=v, stencil="0")
    cp.KW = cp.VARIANTS["other"]
    return v, l


def tension(normal, lam, n=64, positions=8):
    """lattice virial, sum over the links of the stress of the populations and of the bonds (as theory/tension_stencil.py)"""
    q = lam / 0.5
    fl = flat1d.Flat(normal, n, lam, q=q, **cp.KW)
    r, J, _ = fl.solve()
    m0, dm, out = r.sum(), 2 * (r.max() - r.min()), []
    for t in np.linspace(0, 1, positions + 1)[:-1]:
        r, J, e = fl.solve(r0=r, J0=J, mass=m0 + t * dm)
        if e > 1e-10:
            continue
        u, F, f = q * J / r, fl.force(r), flat1d.psi(r)
        pi = r * np.einsum("an,bn->abn", u, u) + 0.5 * (np.einsum("an,bn->abn", u, F) + np.einsum("an,bn->abn", F, u))
        for ee, w in fl.stencil:
            pi = pi + 0.5 * fl.g * w * np.outer(ee, ee)[:, :, None] * (f * np.roll(f, -int(ee @ fl.nu)))[None, None, :]
        out.append((pi[0, 0] - pi[1, 1]).sum() / 2 if tuple(normal) == (1, 0) else pi[0, 1].sum() / np.sqrt(2))
    return float(np.mean(out))


def one(a):
    name, G, lam = a
    setup(name, G)
    rows = sorted(orient_rows("other", lam, ORIENT), key=lambda r: r["theta"])
    th, rs, K = (np.array([r[k] for r in rows]) for k in ("theta", "rho_star", "K"))
    err = max(r["err"] for r in rows)
    g = np.linspace(0, np.pi / 4, 4001)
    even = lambda y: CubicSpline(np.concatenate([-th[1:4][::-1], th, np.pi / 2 - th[-4:-1][::-1]]), np.concatenate([y[1:4][::-1], y, y[-4:-1][::-1]]))(g)  # noqa: E731
    B = {}
    sig = (tension((1, 0), 0.25) + tension((1, 1), 0.25)) / 2
    for kind, f in (("linear", lambda y: np.interp(g, th, y)), ("spline", even)):
        k, r = f(K), f(rs)
        J = k * (np.trapezoid(k * r, g) / np.trapezoid(k, g) - r)
        B[kind] = float(-lam / 3 * np.trapezoid(J * np.cos(4 * g), g) * 8 / np.pi / sig)
    fl = flat1d.Flat((1, 0), 64, 0.25, **cp.KW)
    r = fl.solve()[0]
    d = r.max() - r.min()
    o = dict(psi=name, G=G, Lambda=lam, rho_l=float(r.max()), rho_v=float(r.min()), width=float(d / np.abs(np.gradient(r)).max()), sigma=float(sig), B=B, err=float(err), K_Lambda=[float(K.min() * lam), float(K.max() * lam)])
    print(f"{name} G {G} Lambda {lam:.4f}: density ratio {o['rho_l'] / o['rho_v']:.1f}, width {o['width']:.1f}, sigma {sig:.4f}, B {B['spline'] * 1e4:+.2f}e-4 (linear {B['linear'] * 1e4:+.2f}), err {err:.0e}", flush=True)
    return o


if __name__ == "__main__":
    check = sys.argv[1:] == ["check"]
    jobs = [("sc", -5.5, x) for x in (0.125, 0.25)] if check else [("exp", float(G), x) for G in (sys.argv[1:] or (-9.6, -10.8)) for x in LAMBDAS]
    with ProcessPoolExecutor(2) as ex:
        v = list(ex.map(one, jobs))
    if not check:
        json.dump(v, open(OUT, "w"), indent=1)
        for G in sorted({o["G"] for o in v}, reverse=True):
            w = [o for o in v if o["G"] == G]
            L, b = np.array([o["Lambda"] for o in w]), np.array([o["B"]["spline"] for o in w])
            i = np.where(np.diff(np.sign(b)))[0]
            print(G, "zero", [round(float(CubicSpline(np.log(L), b).roots(extrapolate=False)[0]), 5) and round(float(np.exp(CubicSpline(np.log(L), b).roots(extrapolate=False)[0])), 4)] if len(i) else None)
