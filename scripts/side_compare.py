"""Side-resolved check of the 1/R flux for drops and bubbles (all four Lambda). With m4 fixed by the closure
(bubbles: -m4) and the measured liquid-pressure drive, each side's 1/R flux should equal the inner prediction
Gamma part + q[dJ_side]_4 (drop family for drops, bubble family for bubbles):
   drop:   R (m_side - m4)   - qK D   vs  -q[K Gamma]_dm + q[dJ_side]
   bubble: R (m_side + m4)   + qK D_b vs  -q[K Gamma_b]_dm + q[dJ_side,b]
-> data/closure/side_compare.json"""
import json, os
from pathlib import Path
TAG = os.environ.get("TAG", "")
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
CL2 = 0.16012
g = np.linspace(0, np.pi / 4, 4001)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
def inner(fn, q):
    C = json.load(open(fn))["rows"]; th = np.array([x["theta"] for x in C]); K = ext(th, np.array([x["K"] for x in C]))
    G = -q * kin(K, ext(th, np.array([x["Gamma"] for x in C])))
    return K, G, q * amp4(ext(th, np.array([x["dJ_l"] for x in C]))), q * amp4(ext(th, np.array([x["dJ_v"] for x in C])))
gc = {round(x["Lambda"], 4): x for x in json.load(open(D / "gamma_check.json"))}
ba = {round(x["Lambda"], 4): x for x in json.load(open(D / "bubbles_aws.json"))}
out = []
print("side-resolved 1/R flux (measured at R ~ 20/30/40/60 -> linear 1/R extrapolation | inner prediction)")
for lam in (0.125, 0.1667, 0.25, 0.35):
    L4 = round(lam, 4); q = 2 * lam
    K, Gd, sld, svd = inner(D / f"curved2{TAG}_{lam}.json", q); qK = q * kin(K, np.cos(4 * g))
    _, Gb, slb, svb = inner(D / f"curved_bubble{TAG}_{lam}.json", q)
    m4 = json.load(open(D / f"curved_{lam}.json"))["m4_O1"]
    x = gc[L4]; Rd = np.array(x["R"]); Pd = qK * np.array(x["RP4_l"]) / CL2
    rb = ba[L4]["rows"]; Rb = np.array([r["R"] for r in rb]); Pb = qK * np.array([r["Rp4_liq"] for r in rb]) / CL2
    res = dict(Lambda=L4)
    for tag, R, meas, pred in (("drop liquid", Rd, Rd * (np.array(x["m_l"]) - m4) - Pd, Gd + sld),
                               ("drop vapour", Rd, Rd * (np.array(x["m_v"]) - m4) - Pd, Gd + svd),
                               ("bubble liquid", Rb, Rb * (np.array([r["m_out"] for r in rb]) + m4) + Pb, Gb + slb),
                               ("bubble vapour", Rb, Rb * (np.array([r["m_in"] for r in rb]) + m4) + Pb, Gb + svb)):
        f = np.polyfit(1 / R, meas, 1)
        res[tag] = dict(R=R.tolist(), meas=meas.tolist(), inf=f[1], slope=f[0], pred=pred)
        print(f"Lambda {lam:6.4f} {tag:14s}: {np.round(meas, 4)} -> {f[1]:+.4f} ({f[0]:+.2f}/R) | inner {pred:+.4f}")
    res.update(Gamma_drop=Gd, Gamma_bubble=Gb)
    out.append(res)
json.dump(out, open(D / f"side_compare{TAG}.json", "w"), indent=1)
