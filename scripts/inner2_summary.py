"""Second-order (R^-2) flux of drops from the O(kappa^2) inner problem (data/closure/inner2_<Lambda>.jsonl) against the
R^-2 coefficient of the drops' residual (offset-corrected, first-order prediction with the flat-interface V0,
scripts/v0_consistency.py). Per side: b = -q [K Gamma2]_4 (zero mean flux) + q [dJ2_side]_4, Gamma2 linear in the
first-order liquid velocity V1 (two runs per angle). -> data/closure/inner2_summary.json"""
import json, sys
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
lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25; q = 2 * lam
rows = [json.loads(x) for x in open(D / f"inner2_{lam}.jsonl")]
cur = json.load(open(D / f"curved_{lam}.json"))["rows"]; thc = np.array([x["theta"] for x in cur]); Kc = np.array([x["K"] for x in cur])
# near-axis band (theta < 4 deg): Gamma2 ~ 1.2e-3 theta^-3 is the lattice-band growth of Sec. VII H, treated there
# (contributes ~4e-4 to R m); the regular part is continued flat to the axis by the even extension.
TMIN = float(sys.argv[3]) if len(sys.argv) > 3 else np.radians(4.0)
out = {}
for V1 in sorted({round(r["V1"], 6) for r in rows}):
    LS = float(sys.argv[2]) if len(sys.argv) > 2 else 192.0
    rr = sorted([r for r in rows if round(r["V1"], 6) == V1 and abs(r.get("h", 2e-3) - 2e-3) < 1e-9 and r.get("L", 128) == LS
                 and r.get("fluxc") and r.get("kcut") and not r.get("tang2") and not r.get("variant") and r["theta"] > TMIN], key=lambda r: r["theta"])
    if len(rr) < 3:
        continue
    seen = {}
    for r in rr: seen[round(r["theta"], 6)] = r
    rr = [seen[k] for k in sorted(seen)]
    th = np.array([r["theta"] for r in rr]); K = ext(thc, Kc)
    G2 = ext(th, np.array([r["Gamma2"] for r in rr]))
    # matched side fluxes (bulk mass-source integral), averaged zero by construction
    bl = -q * kin(K, G2) + q * amp4(ext(th, np.array([r["Jc_l"] for r in rr])))
    bv = -q * kin(K, G2) + q * amp4(ext(th, np.array([r["Jc_v"] for r in rr])))
    out[V1] = dict(theta=th.tolist(), Gamma2=[r["Gamma2"] for r in rr], parts={k: [r[f"Gamma2_{k}"] for r in rr] for k in ("C2", "dC1", "NL")},
                   dJ2_l=[r["Jc_l"] for r in rr], b_l=bl, b_v=bv, Gamma2_4=amp4(G2))
    print(f"V1 {V1:+.3f}: angles {np.round(np.degrees(th), 1)}")
    print(f"   Gamma2 {np.round([r['Gamma2'] for r in rr], 3)}  (C2 {np.round([r['Gamma2_C2'] for r in rr], 3)}, C1'P1 {np.round([r['Gamma2_dC1'] for r in rr], 3)}, NL {np.round([r['Gamma2_NL'] for r in rr], 3)})")
    print(f"   matched side flux J_l {np.round([r['Jc_l'] for r in rr], 3)}")
    print(f"   predicted R^-2 coefficient of R m: liquid side {bl:+.3f}, vapour side {bv:+.3f}")
vs = json.load(open(D / "v0_consistency.json")); vv = [x for x in vs if x["kind"] == "drop" and abs(x["Lambda"] - lam) < 1e-3]
if vv:
    x = vv[0]
    print(f"drops (a + b/R fits of the residual with V0): liquid b {x['drop liquid']['fits']['V0'][1]:+.3f}, vapour b {x['drop vapour']['fits']['V0'][1]:+.3f}")
json.dump({str(k): v for k, v in out.items()}, open(D / f"inner2_summary_{lam}.json", "w"), indent=1)

# Linear response to the first-order liquid velocity V1 (Gamma2, Jc are linear in V1 up to O(V1^2) in N''):
# derivatives at the angles run with V1 != 0, continued over theta by the even extension, applied to the full V1 = 0 set.
def pick(V1):
    d = {}
    for r in rows:
        if round(r["V1"], 6) == V1 and r.get("L", 128) == 192.0 and r.get("fluxc") and r.get("kcut") and not r.get("tang2") and not r.get("variant") and r["theta"] > TMIN:
            d[round(r["theta"], 4)] = r
    return d
base = pick(0.0)
for V1 in sorted({round(r["V1"], 6) for r in rows} - {0.0}):
    pv = pick(V1); bk = np.array(sorted(base))
    near = lambda t: bk[np.argmin(abs(bk - t))]  # noqa: E731  (angles within 0.1 deg are paired)
    com = [t for t in sorted(pv) if abs(near(t) - t) < np.radians(0.1)]
    base_at = {t: base[near(t)] for t in com}
    if len(com) < 3:
        continue
    thd = np.array(com)
    dG = np.array([(pv[t]["Gamma2"] - base_at[t]["Gamma2"]) / V1 for t in com])
    dJl = np.array([(pv[t]["Jc_l"] - base_at[t]["Jc_l"]) / V1 for t in com]); dJv = np.array([(pv[t]["Jc_v"] - base_at[t]["Jc_v"]) / V1 for t in com])
    print(f"linear response (from V1 {V1:+.4f} at {np.round(np.degrees(thd), 1)} deg):")
    print(f"   dGamma2/dV1 {np.round(dG, 2)}   / cos4theta {np.round(dG / np.cos(4 * thd), 2)}")
    print(f"   dJc_l/dV1 {np.round(dJl, 2)}   dJc_v/dV1 {np.round(dJv, 2)}")
    K = ext(thc, Kc); tb = np.array(sorted(base))
    G0 = ext(tb, np.array([base[t]["Gamma2"] for t in tb])); Jl0 = ext(tb, np.array([base[t]["Jc_l"] for t in tb])); Jv0 = ext(tb, np.array([base[t]["Jc_v"] for t in tb]))
    sG, sJl, sJv = ext(thd, dG), ext(thd, dJl), ext(thd, dJv)
    out["response"] = dict(theta=thd.tolist(), dGamma2=dG.tolist(), dJc_l=dJl.tolist(), dJc_v=dJv.tolist(),
                           db_l=-q * kin(K, sG) + q * amp4(sJl), db_v=-q * kin(K, sG) + q * amp4(sJv))
    print(f"   db/dV1: liquid {out['response']['db_l']:+.2f}, vapour {out['response']['db_v']:+.2f}")
    for Vt in (V1, float(sys.argv[4]) if len(sys.argv) > 4 else V1):
        bl = -q * kin(K, G0 + Vt * sG) + q * amp4(Jl0 + Vt * sJl); bv = -q * kin(K, G0 + Vt * sG) + q * amp4(Jv0 + Vt * sJv)
        print(f"   V1 {Vt:+.4f}: predicted b liquid {bl:+.3f}, vapour {bv:+.3f}")
        out[f"pred_{Vt:+.4f}"] = dict(b_l=bl, b_v=bv)
json.dump({str(k): v for k, v in out.items()}, open(D / f"inner2_summary_{lam}.json", "w"), indent=1)
