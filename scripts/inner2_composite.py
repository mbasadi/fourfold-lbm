"""Composite near-axis treatment of the second-order flux (drops, Lambda 1/4): the regular second-order layer is used
for theta > theta_m(R) and continued flat below it (the drop's top terrace, offset-averaged first-step angle
theta_m = c sqrt(2/R), c = 2/3 for <sqrt(s0)>). Predicted residual of R(m - m4) - qK D at each R, both sides, with the
O(1/R) liquid velocity V1 (theory -0.0138), against the drops (v0_consistency resid_V0).
-> data/closure/inner2_composite_0.25.json"""
import json, sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def ext(th, v, tm=0.0):
    th, v = np.asarray(th), np.asarray(v)
    if tm > 0:
        vm = np.interp(tm, th, v); keep = th > tm; th = np.r_[tm, th[keep]]; v = np.r_[vm, v[keep]]
        th = np.r_[0.0, th]; v = np.r_[v[0], v]          # flat to the axis
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
lam, q = 0.25, 0.5
c = float(sys.argv[1]) if len(sys.argv) > 1 else 2 / 3
V1 = float(sys.argv[2]) if len(sys.argv) > 2 else -0.0138
rows = [json.loads(x) for x in open(D / f"inner2_{lam}.jsonl")]
def pick(v):
    d = {}
    for r in rows:
        if abs(r["V1"] - v) < 1e-6 and r.get("L") == 192 and r.get("fluxc") and r.get("kcut") and not r.get("tang2") and not r.get("variant") and r["theta"] > np.radians(3):
            d[round(r["theta"], 4)] = r
    return d
b0, bv = pick(0.0), pick(-0.0138)
th = np.array(sorted(b0)); thv = np.array(sorted(bv))
near = lambda t: th[np.argmin(abs(th - t))]  # noqa: E731
dG = np.array([(bv[t]["Gamma2"] - b0[near(t)]["Gamma2"]) / -0.0138 for t in thv])
dJ = np.array([(bv[t]["Jc_l"] - b0[near(t)]["Jc_l"]) / -0.0138 for t in thv])
cur = json.load(open(D / f"curved_{lam}.json"))["rows"]; K = ext([x["theta"] for x in cur], [x["K"] for x in cur])
G0 = np.array([b0[t]["Gamma2"] for t in th]); J0 = np.array([b0[t]["Jc_l"] for t in th])
vc = [x for x in json.load(open(D / "v0_consistency.json")) if x["kind"] == "drop" and abs(x["Lambda"] - lam) < 1e-3][0]
R = np.array(vc["drop liquid"]["R"])
out = dict(c=c, V1=V1, R=R.tolist(), rows=[])
print(f"c = {c:.3f}, V1 = {V1:+.4f}")
for Ri in list(R) + [120.0, 240.0, 1e4]:
    tm = c * np.sqrt(2 / Ri)
    G = ext(th, G0, tm) + V1 * ext(thv, dG, tm); Jl = ext(th, J0, tm) + V1 * ext(thv, dJ, tm)
    common = -q * kin(K, G); diff = q * amp4(Jl)
    bl, bvp = common + diff, common - diff
    out["rows"].append(dict(R=float(Ri), theta_m=float(tm), b_l=bl, b_v=bvp))
    print(f"R {Ri:7.1f}: theta_m {np.degrees(tm):5.1f} deg  b_l {bl:+.3f} b_v {bvp:+.3f}  -> residual b/R: liquid {bl / Ri:+.5f} vapour {bvp / Ri:+.5f}")
for side in ("drop liquid", "drop vapour"):
    print(f"drops {side:12s} resid_V0 {np.round(vc[side]['resid_V0'], 5)}  resid_VR {np.round(vc[side]['resid_VR'], 5)}")
json.dump(out, open(D / f"inner2_composite_{lam}.json", "w"), indent=1)
