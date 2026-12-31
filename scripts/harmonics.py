"""Shape of a large drop in all harmonics cos(n theta), n = 4, 8, 12, from the flux of flat interfaces.
Shape law for mode n (elimination of App. D for a general n): a_n = -(2/n) (nu_l m_l + nu_v m_v)/sigma - Z_n/(sigma R), with one viscosity a_n = -(2/n) nu (m_l + m_v)/sigma - Z_n/(sigma R), hence a_n -> -(4/n) nu m_n/sigma.
harmonics.py            the shape law checked symbolically for n = 4, 8, 12; predictions -> data/closure/harmonics.json
harmonics.py drops DIR  a4, a8, a12 of the drops DIR/eight_*.bin (scripts/symmetric_jobs.py) -> data/closure/eightfold_drops.json
harmonics.py report     comparison"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
D, NU = ROOT / "data/closure", 1 / 6
SIGMA = {k: v["sigma"] for k, v in json.load(open(D / "virial_tension.json")).items()}


def shape_law(n):
    """a_n from the Stokes flow of both phases and the layer conditions, for a general even mode n and different kinematic viscosities nu_l, nu_v of the phases"""
    import sympy as sp

    r, R, nl, nv, s, a, Z, T = sp.symbols("r R nu_l nu_v sigma a Z T", positive=True)
    ml, mv, tl, tv, rl, rv, A, B = sp.symbols("m_l m_v t_l t_v rho_l rho_v A B")
    out = {}
    for side, p, q, rho, nu, m, t in (("l", n, n + 2, rl, nl, ml, tl), ("v", -n, 2 - n, rv, nv, mv, tv)):
        f = A * r**p + B * r**q  # stream function f(r) sin(n theta): u_r = n f/r cos, u_theta = -f' sin
        f = f.subs(sp.solve([(rho * n * f / r).subs(r, R) - m, (-sp.diff(f, r)).subs(r, R) - t], [A, B], dict=True)[0])
        ur, ut, mu = n * f / r, -sp.diff(f, r), rho * nu
        lap = sp.diff(ut, r, 2) + sp.diff(ut, r) / r - (n**2 + 1) * ut / r**2 - 2 * n * ur / r**2
        out[side] = [sp.simplify(x.subs(r, R)) for x in (mu * lap * r / n + 2 * mu * sp.diff(ur, r), mu * (r * sp.diff(ut / r, r) - n * ur / r))]
    N, S = (R * (out["v"][i] - out["l"][i]) for i in (0, 1))
    Q, Tt = -n * (s * a + Z / R), T - s * a
    x = sp.solve([sp.Eq(N, Tt - n * Q), sp.Eq(S, n * Tt - Q)], [a, T], dict=True)[0][a]
    return sp.simplify(x + sp.Rational(2, n) * (nl * ml + nv * mv) / s + Z / (s * R)) == 0


def predict(variant):
    rows = [json.loads(q) for q in open(D / f"orient_{variant}.jsonl")]
    out = []
    for lam in sorted({round(x["Lambda"], 3) for x in rows}):
        w = {tuple(x["normal"]): x for x in rows if abs(x["Lambda"] - lam) < 2e-3 and x["err"] < 1e-9}
        w = sorted(w.values(), key=lambda x: x["theta"])
        if len(w) < 12:
            continue
        g = np.linspace(0, np.pi / 4, 4001)
        f = lambda k: CubicSpline([x["theta"] for x in w], [x[k] for x in w], bc_type=((1, 0.0), (1, 0.0)))(g)  # noqa: E731, B023
        K, r = f("K"), f("rho_star")
        J = 2 * w[0]["Lambda"] * K * (np.trapezoid(K * r, g) / np.trapezoid(K, g) - r)  # flux at nu = 1/6
        m = {n: float(np.trapezoid(J * np.cos(n * g), g) * 8 / np.pi) for n in (4, 8, 12)}
        out.append(dict(model=variant, Lambda=w[0]["Lambda"], m={str(n): v for n, v in m.items()}, a={str(n): -4 / n * NU * v / SIGMA[variant] for n, v in m.items()}))
    return out


def amplitudes(path):
    """mean radius and amplitudes a4, a8, a12 of the density contour (mean of the two bulk densities) of a drop centered on the node L/2"""
    from scipy.ndimage import map_coordinates, spline_filter
    from scipy.optimize import brentq

    L = round((Path(path).stat().st_size / 40) ** 0.5)
    r = np.fromfile(path).reshape(5, L, L)[0]
    level, s, c = (r[L // 2, L // 2] + r[0, 0]) / 2, spline_filter(r, order=5, mode="grid-wrap"), L // 2
    th, R0 = np.arange(720) * np.pi / 360, np.sqrt((r > level).sum() / np.pi)
    q = np.array([brentq(lambda x: map_coordinates(s, [[c + x * np.sin(t)], [c + x * np.cos(t)]], order=5, mode="grid-wrap", prefilter=False)[0] - level, R0 - 4, R0 + 4, xtol=1e-11) for t in th])  # noqa: B023
    return dict(R=float(q.mean()), **{f"a{n}": float(2 * np.mean(q * np.cos(n * th)) / q.mean()) for n in (4, 8, 12)})


def measure(path):
    lam, R, k = re.match(r"eight_G-5.5_L([\d.]+)_R(\d+)_k(\d)", Path(path).stem).groups()
    return dict(Lambda=float(lam), Rt=int(R), k=int(k), taup=2.0, **amplitudes(path))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("shape law for n = 4, 8, 12:", [shape_law(n) for n in (4, 8, 12)])
        out = [o for v in ("G-5.0", "G-5.5", "G-5.8", "stencil6", "stencil8") for o in predict(v)]
        json.dump(out, open(D / "harmonics.json", "w"), indent=1)
        for o in out:
            print(f"{o['model']:8s} Lambda {o['Lambda']:.4f}: a4 {o['a']['4'] * 1e4:+7.2f}, a8 {o['a']['8'] * 1e4:+6.2f}, a12 {o['a']['12'] * 1e4:+6.2f} (1e-4)")
    if sys.argv[1:2] == ["drops"]:
        json.dump([measure(f) for f in sorted(Path(sys.argv[2]).glob("eight_*.bin"))], open(D / "eightfold_drops.json", "w"), indent=1)
    if len(sys.argv) > 1:
        v, p = json.load(open(D / "eightfold_drops.json")), json.load(open(D / "harmonics.json"))
        for lam in sorted({o["Lambda"] for o in v}):
            print("prediction, R -> infinity:", {n: round([o for o in p if o["model"] == "G-5.5" and abs(o["Lambda"] - lam) < 2e-3][0]["a"][n] * 1e4, 2) for n in ("4", "8", "12")})
            for R in sorted({o["Rt"] for o in v}):
                w = np.array([[o["R"], o["a4"] * 1e4, o["a8"] * 1e4, o["a12"] * 1e4] for o in v if (o["Lambda"], o["Rt"]) == (lam, R)])
                print(f"Lambda {lam} R {w[:, 0].mean():.1f}: a4 {w[:, 1].mean():+.2f}, a8 {w[:, 2].mean():+.2f} (single drops {w[:, 2].min():+.2f} to {w[:, 2].max():+.2f}), a12 {w[:, 3].mean():+.2f} (1e-4), n {len(w)}")
