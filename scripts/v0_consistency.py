"""First-order flux with the order-one liquid velocity of the strict expansion.
The inner family carries a liquid tangential velocity V; the first-order prediction is linear in it,
pred(V) = pred(V_used) + s (V - V_used), s from inner-problem scans at two velocities (theory/scan_U.py for drops,
theory/curved_scan_bubble.py for bubbles). The families were built with the linearly extrapolated V of the drops (drops)
and V_b = -0.0021 (bubbles, Lambda 1/4); the strict expansion needs V0 from flat interfaces (Marangoni flow).
Compares side-resolved residuals (offset-corrected, as scripts/side_compare.py) for V_used, V0 and V(R).
-> data/closure/v0_consistency.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
g = np.linspace(0, np.pi / 4, 4001)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
def pred(rows, q, sub=None):
    th = np.array([x["theta"] for x in rows]); K = ext(th, np.array([x["K"] for x in rows]))
    G = -q * kin(K, ext(th, np.array([x["Gamma"] for x in rows])))
    return G + q * amp4(ext(th, np.array([x["dJ_l"] for x in rows]))), G + q * amp4(ext(th, np.array([x["dJ_v"] for x in rows])))
def match(a, b):  # rows of a at the angles of b
    tb = [round(x["theta"], 6) for x in b]
    return [x for x in a if round(x["theta"], 6) in tb]
sc = {round(x["Lambda"], 4): x for x in json.load(open(D / "side_compare.json"))}
ot = {round(x["Lambda"], 4): x for x in json.load(open(D / "outer_tangential.json"))}
o1 = {round(x["Lambda"], 4): x for x in json.load(open(D / "o1_outer.json"))}
ba = {round(x["Lambda"], 4): x for x in json.load(open(D / "bubbles_aws.json"))}
Td = json.load(open(D / "terrace_linear.json")); Tb = json.load(open(D / "terrace_linear_bubbles.json"))
V0b = {0.125: -0.00153, 0.1667: -0.00211, 0.25: -0.00294, 0.35: -0.00360}   # bubble Marangoni flow (exterior liquid)
out = []
for L, kind in ((0.125, "drop"), (0.25, "drop"), (0.35, "drop"), (0.25, "bubble")):
    q = 2 * L; L4 = round(L, 4)
    if kind == "drop":
        f0 = D / f"curved2U_{L}_0.0.json"
        if not f0.exists(): print("missing", f0); continue
        base = json.load(open(D / f"curved2_{L}.json"))["rows"]; s0 = json.load(open(f0))["rows"]
        Vused = ot[L4]["ut_l_inf"]; b6 = match(base, s0)
        pb, p0 = pred(b6, q), pred(s0, q); slope = [(pb[i] - p0[i]) / Vused for i in (0, 1)]
        V0 = o1[L4]["pred"]["V_l"]; VR = np.array(ot[L4]["ut_l"]); keys = ("drop liquid", "drop vapour"); T = Td
    else:
        fa, fb = D / f"curved_bubbleVa_{L}.json", D / f"curved_bubbleVb_{L}.json"
        if not (fa.exists() and fb.exists()): print("missing bubble scans"); continue
        new = json.load(open(fa))["rows"] + json.load(open(fb))["rows"]; new.sort(key=lambda x: x["theta"])
        base = json.load(open(D / f"curved_bubble_{L}.json")); Vused = base["V_b"]; b = match(base["rows"], new)
        pb, pn = pred(b, q), pred(new, q); slope = [(pn[i] - pb[i]) / (-0.0026 - Vused) for i in (0, 1)]
        V0 = V0b[L]; VR = np.array([r["V_liq"] for r in ba[L4]["rows"]]); keys = ("bubble liquid", "bubble vapour"); T = Tb
    x = sc[L4]; tl = [t for t in T if abs(t["Lambda"] - L) < 1e-3]; corr = np.array([np.mean(t["R"]) * t["pred_mean"] for t in tl])
    res = dict(Lambda=L4, kind=kind, slope=slope, V_used=Vused, V0=V0, V_R=VR.tolist())
    for i, k in enumerate(keys):
        R = np.array(x[k]["R"]); meas = np.array(x[k]["meas"]) - corr; p = x[k]["pred"]
        sg = 1.0  # side_compare stores bubble predictions in the same frame as their measurement
        r_used = meas - p; r_V0 = meas - (p + sg * slope[i] * (V0 - Vused)); r_VR = meas - (p + sg * slope[i] * (VR - Vused))
        A = np.c_[np.ones(4), 1 / R]
        fits = {n: np.linalg.lstsq(A, y, rcond=None)[0].tolist() for n, y in (("used", r_used), ("V0", r_V0), ("VR", r_VR))}
        res[k] = dict(R=R.tolist(), resid_used=r_used.tolist(), resid_V0=r_V0.tolist(), resid_VR=r_VR.tolist(), fits=fits)
        print(f"Lambda {L} {k:13s} slope {slope[i]:+7.2f}  V_used {Vused:+.5f} V0 {V0:+.5f} | resid used {np.round(r_used, 4)} | V0 {np.round(r_V0, 4)} | V(R) {np.round(r_VR, 4)}"
              f" | a+b/R: V0 ({fits['V0'][0]:+.4f}, {fits['V0'][1]:+.3f}), V(R) ({fits['VR'][0]:+.4f}, {fits['VR'][1]:+.3f})")
    out.append(res)
json.dump(out, open(D / "v0_consistency.json", "w"), indent=1)
