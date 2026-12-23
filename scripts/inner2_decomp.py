"""Decomposition of the second-order density shift Gamma2 (drops, Lambda 1/4, V1 = 0) by first-order drive: runs with the
first-order through-flux (J1), the vapour shear of the O(1) flow (SV) or the liquid shear (SL) switched off
(inner2.py VARIANT). Contribution of a drive = Gamma2(all) - Gamma2(without it), fitted on the available angles with
a + b cos4t + c cos8t, and its share of the common R^-2 coefficient -q [K Gamma2]_4 (zero mean flux).
-> data/closure/inner2_decomp_0.25.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
q = 0.5
rows = [json.loads(x) for x in open(D / "inner2_0.25.jsonl")]
ok = lambda r: r.get("L") == 192 and r.get("fluxc") and r.get("kcut") and r["V1"] == 0 and not r.get("tang2")  # noqa: E731
base = {round(r["theta"], 4): r for r in rows if ok(r) and not r.get("variant")}
cur = json.load(open(D / "curved_0.25.json"))["rows"]; K = ext(np.array([x["theta"] for x in cur]), np.array([x["K"] for x in cur]))
out = {}
for v in ("J1", "SV", "SL"):
    vr = {round(r["theta"], 4): r for r in rows if ok(r) and r.get("variant") == v}
    th = np.array(sorted(set(vr) & set(base)))
    if len(th) < 3:
        print(v, "angles", np.round(np.degrees(th), 1)); continue
    res = {}
    for key in ("Gamma2", "Gamma2_C2", "Gamma2_dC1", "Gamma2_NL", "Jc_l"):
        d = np.array([base[t][key] - vr[t][key] for t in th])
        A = np.c_[np.ones(len(th)), np.cos(4 * th), np.cos(8 * th)]
        c = np.linalg.lstsq(A, d, rcond=None)[0]
        f = c[0] + c[1] * np.cos(4 * g) + c[2] * np.cos(8 * g)
        res[key] = dict(theta=th.tolist(), delta=d.tolist(), fit=c.tolist(), common=-q * kin(K, f) if key.startswith("Gamma2") else q * amp4(f))
    out[v] = res
    print(f"{v}: angles {np.round(np.degrees(th), 1)}  dGamma2 {np.round(res['Gamma2']['delta'], 3)} -> share of common b {res['Gamma2']['common']:+.3f} "
          f"(C2 {res['Gamma2_C2']['common']:+.3f}, C1'P1 {res['Gamma2_dC1']['common']:+.3f}, NL {res['Gamma2_NL']['common']:+.3f}); side term {res['Jc_l']['common']:+.3f}")
json.dump(out, open(D / "inner2_decomp_0.25.json", "w"), indent=1)
