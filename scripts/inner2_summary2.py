"""R^-2 coefficients of the 1/R-reduced flux for drops and bubbles (Lambda 1/4) from the second-order inner problem with
the second-order tangential translation pinned (UT2 = 0) and the full order-one shear (MSHEAR = 1), against the
simulations. Drop:   b_side = -q[K Gamma2]_4 + q[Jc_side]_4  (code = physical frame)
         Bubble: b_side = -( -q[K Gamma2_code]_4 + q[Jc_side,code]_4 )  (kappa_code = -1/R: outward R^-2 flux = -J2_code)
Regular range from 4 deg, flat to the axis. Data: v0_consistency.json fits a + b/R of the residual with the order-one V0
("V0") and with each radius's own liquid velocity ("V_R", i.e. the 1/R flow removed, to compare with V1 = 0).
-> data/closure/inner2_summary2_0.25.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def ext(th, v):
    th, v = np.asarray(th), np.asarray(v)
    th = np.r_[0.0, th]; v = np.r_[v[0], v]
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
lam, q = 0.25, 0.5
cur = json.load(open(D / f"curved_{lam}.json"))["rows"]; K = ext([x["theta"] for x in cur], [x["K"] for x in cur])
rows = [json.loads(x) for x in open(D / f"inner2_{lam}.jsonl")]
vc = {x["kind"]: x for x in json.load(open(D / "v0_consistency.json")) if abs(x["Lambda"] - lam) < 1e-3}
out = {}
for kind, sgn in (("drop", 1.0), ("bubble", -1.0)):
    d = {}
    for r in rows:
        if r.get("kind", "drop") == kind and r.get("ut2") == "0" and r.get("mshear") and r.get("fluxc") and r["V1"] == 0 and not r.get("variant") and not r.get("tang2"):
            t = r.get("theta_phys", r["theta"])
            if t > np.radians(4):
                d[round(t, 4)] = r
    if len(d) < 3:
        print(kind, "angles", sorted(np.round(np.degrees(list(d)), 1))); continue
    th = np.array(sorted(d))
    G2 = np.array([d[t]["Gamma2"] for t in th]); Jl = np.array([d[t]["Jc_l"] for t in th]); Jv = np.array([d[t]["Jc_v"] for t in th])
    common = sgn * (-q * kin(K, ext(th, G2)))
    bl = common + sgn * q * amp4(ext(th, Jl)); bv = common + sgn * q * amp4(ext(th, Jv))
    pieces = {k: sgn * (-q * kin(K, ext(th, np.array([d[t][f"Gamma2_{k}"] for t in th])))) for k in ("C2", "dC1", "NL")}
    dat = vc[kind]
    fits = {s: {m: dat[f"{kind} {s}"]["fits"][m] for m in ("V0", "VR")} for s in ("liquid", "vapour")}
    out[kind] = dict(theta=th.tolist(), Gamma2=G2.tolist(), Jc_l=Jl.tolist(), Jc_v=Jv.tolist(), b_l=bl, b_v=bv, common=common,
                     pieces=pieces, data=fits)
    print(f"{kind}: angles {np.round(np.degrees(th), 1)}")
    print(f"   Gamma2 {np.round(G2, 3)}")
    print(f"   predicted b (1/R flow removed): liquid {bl:+.3f}, vapour {bv:+.3f}; common {common:+.3f} "
          f"(C2 {pieces['C2']:+.3f}, C1'P1 {pieces['dC1']:+.3f}, NL {pieces['NL']:+.3f})")
    for s in ("liquid", "vapour"):
        print(f"   data {s}: V_R fit {fits[s]["VR"]}, V0 fit {fits[s]['V0']}")
json.dump(out, open(D / f"inner2_summary2_{lam}.json", "w"), indent=1)
