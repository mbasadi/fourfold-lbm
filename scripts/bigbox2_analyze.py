"""Offset-averaged big drops (cloud/bigbox2_jobs.sh): a4 (as in the maps, four initial radii averaged),
the fourfold flux m (theory/interface_stress.py), fits a4 = B + A/R (+ C/R^2), and comparison with the
flux prediction (data/closure/closure2_G-5.5.json). Usage: bigbox2_analyze.py DIR"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "theory"))
import an  # noqa: E402
from interface_stress import conditions  # noqa: E402

d = Path(sys.argv[1])
rows = defaultdict(list)
for f in sorted(d.glob("ob_L*_R*_k*_*.bin")):
    parts = f.stem.split("_")
    L, rt, k, lam = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:]), float(parts[4])
    a = an.load(str(f), L)
    o = an.measure(a[0])
    c = conditions(str(f), L, win=(5, int(0.6 * rt)))
    rows[(lam, rt)].append(dict(k=k, Req=o["Req"], a4=o["a4"], a4R=o["a4"] * o["Req"], m=(c["m_l"] + c["m_v"]) / 2))
pred = {round(p["Lambda"], 3): p for p in json.load(open(ROOT / "data/closure/closure2_G-5.5.json"))}
out = []
nu, sig = 1 / 6, 0.0636  # asymptotic (virial) tension, as in the prediction; was 0.059 (small-drop Laplace) before 2026-12-06
for lam in sorted({k[0] for k in rows}):
    R, a4R, m, sd = [], [], [], []
    for rt in sorted({k[1] for k in rows if k[0] == lam}):
        rr = rows[(lam, rt)]
        R.append(np.mean([x["Req"] for x in rr]))
        a4R.append(np.mean([x["a4R"] for x in rr]))
        sd.append(np.std([x["a4R"] for x in rr]))
        m.append(np.mean([x["m"] for x in rr]))
    R, a4R, m = map(np.array, (R, a4R, m))
    a4 = a4R / R
    lin = np.polyfit(1 / R, a4, 1)
    quad = np.polyfit(1 / R, a4, 2)
    lin_big = np.polyfit(1 / R[1:], a4[1:], 1)
    resid_lin = a4 - np.polyval(lin, 1 / R)
    ml = np.polyfit(1 / R, m, 1)[-1]
    mq = np.polyfit(1 / R, m, 2)[-1]
    res = a4 + nu * m / sig
    rl, rq = np.polyfit(1 / R, res, 1)[-1], np.polyfit(1 / R, res, 2)[-1]
    p = pred[round(lam, 3)] if round(lam, 3) in pred else pred[min(pred, key=lambda x: abs(x - lam))]
    row = dict(Lambda=lam, R=R.tolist(), a4R=a4R.tolist(), a4R_sd=sd, m=m.tolist(), B_lin=lin[-1], A_lin=lin[-2],
               B_quad=quad[-1], B_lin_R30_60=lin_big[-1], lin_resid=resid_lin.tolist(), m0_lin=ml, m0_quad=mq,
               res_lin=rl, res_quad=rq, B_flux_pred=-nu * 2 * lam * p["J4"] / sig, m0_pred=2 * lam * p["J4"])
    out.append(row)
    print(f"Lambda {lam:.4f}: R {np.round(R, 1)}  a4R {np.round(a4R, 5)} (sd over offsets {np.round(sd, 5)})")
    print(f"   B lin {lin[-1]:+.2e} (A {lin[-2]:+.4f}, resid {np.abs(resid_lin).max():.1e}), quad {quad[-1]:+.2e}, lin R30-60 {lin_big[-1]:+.2e}"
          f" | predicted B_flux {-nu * 2 * lam * p['J4'] / sig:+.2e}")
    print(f"   m0 lin {ml:+.2e} quad {mq:+.2e} predicted {2 * lam * p['J4']:+.2e} | a4 + nu m/sigma -> lin {rl:+.2e} quad {rq:+.2e}")
json.dump(out, open(ROOT / "data/closure/bigbox2_summary.json", "w"), indent=1)
