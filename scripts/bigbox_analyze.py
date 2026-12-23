"""Big-box drops (box/R = 8; R 20, 30, 40; cloud/bigbox_jobs.sh): convergence, B from a4 = B + A/R
(and with a 1/R^2 term), size-extrapolated O(1) flux m4, and comparison with the flat-interface
closure (data/closure/closure_predict_G-5.5.json). Usage: bigbox_analyze.py DIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory"))
from interface_stress import conditions  # noqa: E402

d = Path(sys.argv[1])
pred = {round(p["Lambda"], 4): p for p in json.load(open(Path(__file__).resolve().parents[1] / "data/closure/closure_predict_G-5.5.json"))}
lams = ["0.0625", "0.125", "0.1667", "0.2", "0.25", "0.35", "0.5625", "1.0"]
out = []
for lam in lams:
    rows = []
    for L, R0 in ((160, 20), (240, 30), (320, 40)):
        f = d / f"bb_L{L}_R{R0}_{lam}.bin"
        if not f.exists():
            continue
        o = conditions(str(f), L, win=(5, int(0.6 * R0)))
        half = sorted(d.glob(f"bb_L{L}_R{R0}_{lam}.bin.[1-9]*"))
        if half:
            oh = conditions(str(half[0]), L, win=(5, int(0.6 * R0)))
            o["a4_half"] = oh["a4"]
        rows.append(o)
    if len(rows) < 2:
        continue
    R = np.array([o["R"] for o in rows]); a4 = np.array([o["a4"] for o in rows])
    m = np.array([(o["m_l"] + o["m_v"]) / 2 for o in rows])
    X = np.column_stack([np.ones_like(R), 1 / R])
    B, A = np.linalg.lstsq(X, a4, rcond=None)[0]
    Bq = np.linalg.lstsq(np.column_stack([X, 1 / R**2]), a4, rcond=None)[0][0] if len(R) >= 3 else np.nan
    m0 = np.linalg.lstsq(X, m, rcond=None)[0][0]
    lamf = float(lam)
    p = pred.get(round(lamf, 4)) or pred.get(round(1 / 6, 4) if lam == "0.1667" else -1)
    q = 2 * lamf  # tau+ = 1
    row = dict(Lambda=lamf, R=R.tolist(), a4=a4.tolist(), a4_half=[o.get("a4_half") for o in rows],
               B=B, A=A, B_quad=Bq, m0=m0, B_from_m0=-(1 / 6) * m0 / 0.059,
               m0_pred=q * p["a4"] if p else None, B_flux_pred=p["B_pred"] if p else None)
    out.append(row)
    print(f"Lambda {lamf:.4f}: R {np.round(R,1)}  a4 {np.array2string(a4, precision=5)}  conv(half->final) "
          f"{[None if o.get('a4_half') is None else round(o['a4'] - o['a4_half'], 7) for o in rows]}")
    print(f"   B {B:+.2e} (with 1/R^2: {Bq:+.2e})  A {A:+.4f}   O(1) flux m4 {m0:+.2e} "
          f"(predicted {row['m0_pred'] if row['m0_pred'] is None else round(row['m0_pred'], 6)})  "
          f"-nu m0/sigma {row['B_from_m0']:+.2e}  B_flux pred {row['B_flux_pred']}")
json.dump(out, open(d / "bigbox_summary.json", "w"), indent=1)
