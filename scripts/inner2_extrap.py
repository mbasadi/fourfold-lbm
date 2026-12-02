"""Sensitivity of the second-order liquid-density intercept Gamma2 (drops, Lambda 1/4, V1 = 0) to the bulk extrapolation,
from the saved second-order profiles (inner2.py SAVE): polynomial degree and fit range on the liquid side, and the
resulting common R^-2 coefficient -q[K Gamma2]_4 (regular range from 4 deg, flat to the axis).
Usage: inner2_extrap.py [prefix] -> prints; data/closure/inner2_extrap_0.25.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
L = float(sys.argv[2]) if len(sys.argv) > 2 else 192.0
pref = sys.argv[1] if len(sys.argv) > 1 else "/tmp/prof/f_"
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
cur = json.load(open(D / "curved_0.25.json"))["rows"]; K = ext(np.array([x["theta"] for x in cur]), np.array([x["K"] for x in cur]))
fits = [(8, 26, 3), (10, 26, 3), (12, 26, 3), (8, 26, 2), (12, 26, 2), (14, 26, 2), (12, 26, 1), (14, 26, 1), (18, 26, 1)]
files = sorted(glob.glob(pref + "*.npz"), key=lambda s: float(re.findall(r"_([\d.]+)\.npz", s)[0]))
th, G = [], []
for f in files:
    deg = float(re.findall(r"_([\d.]+)\.npz", f)[0])
    if deg < 4:
        continue
    d = np.load(f); zz = ((d["z"] + L / 2) % L) - L / 2
    row = []
    for a, b, dg in fits:
        sel = (zz < -a) & (zz > -b); row.append(np.polynomial.polynomial.polyfit(zz[sel], d["r2"][sel], dg)[0])
    th.append(np.radians(deg)); G.append(row)
th, G = np.array(th), np.array(G)
out = dict(theta=th.tolist(), fits=fits, Gamma2=G.tolist(), common=[])
print("deg   " + "  ".join(f"{a}-{b}d{dg}" for a, b, dg in fits))
for t, r in zip(th, G):
    print(f"{np.degrees(t):5.2f} " + "  ".join(f"{x:+8.3f}" for x in r))
for j, (a, b, dg) in enumerate(fits):
    c = -0.5 * kin(K, ext(th, G[:, j])); out["common"].append(c)
    print(f"fit {a}-{b} deg {dg}: common R^-2 coefficient {c:+.3f}")
json.dump(out, open(D / "inner2_extrap_0.25.json", "w"), indent=1)
