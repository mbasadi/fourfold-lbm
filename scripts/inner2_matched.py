"""R^-2 coefficients from the saved second-order profiles with matched (non-extrapolated) intercepts
(theory/bulk_match.py): the bulk source is at most quadratic in phi (products of first-order bulk fields, which are
linear), so it is fitted with a quadratic on [a, 33] lu where the layer tails of the source are below 1e-4 (a = 18-22);
the particular bulk solution with zero constants is subtracted and the constants are the matched intercepts.
Zero through-flux: Gamma_eq = Gamma_l - Jbar / K with Jbar the mean of the two sides' matched fluxes, side fluxes
measured from Jbar. Drop b = -q[K Gamma_eq]_4 + q[Jc_side]_4; bubble b = -(same in code quantities).
Usage: inner2_matched.py -> data/closure/inner2_matched_0.25.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory"))
import bulk_match as bm
D = Path(__file__).resolve().parents[1] / "data/closure"
q = 0.5
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def ext(th, v):
    th = np.r_[0.0, th]; v = np.r_[v[0], v]
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
cur = json.load(open(D / "curved_0.25.json"))["rows"]; thc = np.array([x["theta"] for x in cur]); Kc = np.array([x["K"] for x in cur])
K = ext(thc, Kc)
out = {}
for kind, pref, sgn in (("drop", "/tmp/prof/d3_", 1.0), ("bubble", "/tmp/prof/b3_", -1.0)):
    files = sorted(glob.glob(pref + "*.npz"), key=lambda s: float(re.findall(r"_([\d.]+)\.npz", s)[0]))
    for a in (18, 20, 22):
        th, G, Jl, Jv, Gs = [], [], [], [], []
        for f in files:
            deg = float(re.findall(r"_([\d.]+)\.npz", f)[0])
            if deg < 4:
                continue
            z = np.load(f); t = np.radians(deg); tc = t + (np.pi if kind == "bubble" else 0.0)
            ml = bm.matched(z, tc, -1, a, 33, 2); mv = bm.matched(z, tc, 1, a, 33, 2)
            Jbar = 0.5 * (ml["Jc"] + mv["Jc"]); Kt = np.interp(t, thc, Kc)
            th.append(t); G.append(ml["Gamma"] - Jbar / Kt); Jl.append(ml["Jc"] - Jbar); Jv.append(mv["Jc"] - Jbar); Gs.append(ml["Gamma"])
        th, G, Jl, Jv = map(np.array, (th, G, Jl, Jv))
        common = sgn * (-q * kin(K, ext(th, G)))
        bl = common + sgn * q * amp4(ext(th, Jl)); bv = common + sgn * q * amp4(ext(th, Jv))
        out[f"{kind} a={a}"] = dict(theta=th.tolist(), Gamma_eq=G.tolist(), Gamma_l=Gs, Jc_l=Jl.tolist(), Jc_v=Jv.tolist(), b_l=bl, b_v=bv, common=common)
        print(f"{kind:6s} a={a}: b_l {bl:+.3f} b_v {bv:+.3f} common {common:+.3f} l-v {bl - bv:+.3f} | Gamma_eq {np.round(G, 2)}")
json.dump(out, open(D / "inner2_matched_0.25.json", "w"), indent=1)
