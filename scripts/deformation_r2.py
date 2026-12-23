"""R^-2 flux from the drop's own fourfold deformation (Lambda 1/4). The interface r = R(1 + a4 cos4theta) has local
curvature (1 + 15 a4 cos4theta)/R, and the first-order curvature response (zero-flux density shift Gamma1 and side
fluxes dJ, both per unit curvature) follows the local curvature. With a4 = B + A/R (measured), the A part adds to the
R^-2 coefficients b_side = -q[K Gamma1 15 A cos4]_4 + q[dJ_side 15 A cos4]_4 (drop; for bubbles the same with the
code-frame Gamma_b and dJ, the curvature magnitude entering both the code response and the outward flux with one sign).
The B part adds the same with B to the 1/R coefficient. -> data/closure/deformation_r2_0.25.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
q = 0.5
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def ext(t, v):
    t, v = np.asarray(t), np.asarray(v)
    tt = np.concatenate([-t[::-1], t, np.pi / 2 - t[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(tt)
    return np.interp(g, tt[o], w[o])
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
cur = json.load(open(D / "curved_0.25.json"))["rows"]; K = ext([x["theta"] for x in cur], [x["K"] for x in cur])
bub = [x for x in json.load(open(D / "bubbles_aws.json")) if abs(x["Lambda"] - 0.25) < 1e-3][0]
srcs = {"drop": (json.load(open(D / "curved2_0.25.json"))["rows"], bub["A_drop_fit"], bub["B_drop_fit"]),
        "bubble": (json.load(open(D / "curved_bubble_0.25.json"))["rows"], bub["A_bubble"], bub["B_bubble"])}
out = {}
for kind, (rows, A, B) in srcs.items():
    th = [x["theta"] for x in rows]
    G, Jl, Jv = ext(th, [x["Gamma"] for x in rows]), ext(th, [x["dJ_l"] for x in rows]), ext(th, [x["dJ_v"] for x in rows])
    c4 = 15 * np.cos(4 * g)
    common = -q * kin(K, G * c4)
    res = {}
    for nm, X in (("A", A), ("B", B)):
        res[nm] = dict(value=X, b_l=X * (common + q * amp4(Jl * c4)), b_v=X * (common + q * amp4(Jv * c4)), common=X * common)
    out[kind] = res
    print(f"{kind}: A {A:+.4f} -> R^-2: b_l {res['A']['b_l']:+.3f} b_v {res['A']['b_v']:+.3f} (common {res['A']['common']:+.3f});"
          f"  B {B:+.6f} -> 1/R: {res['B']['b_l']:+.5f} / {res['B']['b_v']:+.5f}")
json.dump(out, open(D / "deformation_r2_0.25.json", "w"), indent=1)
