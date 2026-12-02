"""R^-2 coefficients with far-field extraction of the second-order intercepts (saved profiles, inner2.py SAVE).
A long-slab check (L = 288, window 60 lu; bubble 25 deg) shows the intercepts converge only when the fit starts beyond
the layer tails of the source (~16-20 lu): the liquid density is cubic in phi there (intercept -0.04 +- 0.01 for fits
from 16-30 lu out to 33-56 lu, against -0.44 from the 8-26 lu fit used in the solve), and the normal mass flux is
quartic (intercepts converge for degree 4). Fluxes enter directly: b_side = -q[K Gamma]_4 + q[Jc_side]_4 with Gamma
and Jc_side the intercepts of the solved state, whatever through-flux it carries.
Usage: inner2_farfit.py [a b] -> data/closure/inner2_farfit_0.25.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
a, b = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (16.0, 33.0)
q, L = 0.5, 192.0
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def ext(th, v):
    th = np.r_[0.0, th]; v = np.r_[v[0], v]
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
cur = json.load(open(D / "curved_0.25.json"))["rows"]; K = ext(np.array([x["theta"] for x in cur]), np.array([x["K"] for x in cur]))
out = {}
for kind, pref, sgn in (("drop", "/tmp/prof/d3_", 1.0), ("bubble", "/tmp/prof/b3_", -1.0)):
    files = sorted(glob.glob(pref + "*.npz"), key=lambda s: float(re.findall(r"_([\d.]+)\.npz", s)[0]))
    th, G, Jl, Jv = [], [], [], []
    for f in files:
        deg = float(re.findall(r"_([\d.]+)\.npz", f)[0])
        if deg < 4:
            continue
        z = np.load(f); zz = ((z["z"] + L / 2) % L) - L / 2; Jn = z["nh"] @ z["J2"]
        fit = lambda y, side, dg: np.polynomial.polynomial.polyfit(zz[(side * zz > a) & (side * zz < b)], y[(side * zz > a) & (side * zz < b)], dg)[0]  # noqa: E731
        th.append(np.radians(deg)); G.append(fit(z["r2"], -1, 3)); Jl.append(fit(Jn, -1, 4)); Jv.append(fit(Jn, 1, 4))
    th, G, Jl, Jv = map(np.array, (th, G, Jl, Jv))
    tg = sgn * (-q * kin(K, ext(th, G))); bl = tg + sgn * q * amp4(ext(th, Jl)); bv = tg + sgn * q * amp4(ext(th, Jv))
    Jbar = 0.5 * (Jl + Jv)
    out[kind] = dict(window=[a, b], theta=th.tolist(), Gamma=G.tolist(), Jc_l=Jl.tolist(), Jc_v=Jv.tolist(), b_l=bl, b_v=bv, common=0.5 * (bl + bv))
    print(f"{kind:6s} [{a:.0f},{b:.0f}]: b_l {bl:+.3f} b_v {bv:+.3f} common {0.5 * (bl + bv):+.3f} (density term {tg:+.3f}, through-flux term {sgn * q * amp4(ext(th, Jbar)):+.3f})")
    print(f"        Gamma {np.round(G, 2)}\n        Jbar  {np.round(Jbar, 2)}")
json.dump(out, open(D / "inner2_farfit_0.25.json", "w"), indent=1)
