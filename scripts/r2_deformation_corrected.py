"""Drops' and bubbles' R^-2 residuals with their own fourfold deformation removed (Lambda 1/4).
The first-order prediction assumes a circle; the measured interface r = R(1 + a4 cos4theta) has local curvature
(1 + 15 a4 cos4theta)/R, so the first-order curvature response adds U a4(R) to the 1/R-reduced flux, with
U = -q[K Gamma1 15cos4]_4 + q[dJ_side 15cos4]_4 (scripts/deformation_r2.py, per unit a4). Measured a4R per radius
(drops: bigbox2_summary; bubbles: bubbles_aws), subtracted from the residuals (v0_consistency, with each radius's own
liquid velocity, i.e. the 1/R flow removed), then fitted with a + b/R and with b/R alone (first order exact).
-> data/closure/r2_deformation_corrected_0.25.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
dfm = json.load(open(D / "deformation_r2_0.25.json"))
vc = {x["kind"]: x for x in json.load(open(D / "v0_consistency.json")) if abs(x["Lambda"] - 0.25) < 1e-3}
bb = [x for x in json.load(open(D / "bigbox2_summary.json")) if abs(x["Lambda"] - 0.25) < 1e-3][0]
ba = [x for x in json.load(open(D / "bubbles_aws.json")) if abs(x["Lambda"] - 0.25) < 1e-3][0]
a4src = {"drop": (np.array(bb["R"]), np.array(bb["a4R"]) / np.array(bb["R"])),
         "bubble": (np.array([r["R"] for r in ba["rows"]]), np.array([r["a4R"] for r in ba["rows"]]) / np.array([r["R"] for r in ba["rows"]]))}
out = {}
for kind in ("drop", "bubble"):
    Ra, a4 = a4src[kind]
    for side, key in (("liquid", "b_l"), ("vapour", "b_v")):
        x = vc[kind][f"{kind} {side}"]; R = np.array(x["R"]); r = np.array(x["resid_VR"])
        U = dfm[kind]["A"][key] / dfm[kind]["A"]["value"]           # per unit a4
        a4R = np.interp(R, Ra, a4) if not np.allclose(R, Ra, atol=0.5) else a4
        rc = r - U * a4R
        A2 = np.c_[np.ones_like(R), 1 / R]; ab = np.linalg.lstsq(A2, rc, rcond=None)[0]
        b0 = np.linalg.lstsq((1 / R)[:, None], rc, rcond=None)[0][0]
        out[f"{kind} {side}"] = dict(R=R.tolist(), a4=a4R.tolist(), U=U, resid=r.tolist(), corrected=rc.tolist(), a=ab[0], b=ab[1], b_a0=b0)
        print(f"{kind:6s} {side:6s}: U {U:.2f}  a4 {np.round(a4R * 1e3, 3)}e-3  corrected {np.round(rc, 4)} -> a+b/R: a {ab[0]:+.4f} b {ab[1]:+.3f} | b/R: b {b0:+.3f}")
    c1 = 0.5 * (out[f"{kind} liquid"]["b"] + out[f"{kind} vapour"]["b"]); c0 = 0.5 * (out[f"{kind} liquid"]["b_a0"] + out[f"{kind} vapour"]["b_a0"])
    out[f"{kind} common"] = dict(free_a=c1, a0=c0)
    print(f"{kind:6s} common: {c1:+.3f} (a free), {c0:+.3f} (a = 0)")
json.dump(out, open(D / "r2_deformation_corrected_0.25.json", "w"), indent=1)
