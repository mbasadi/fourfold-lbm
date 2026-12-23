"""Step 2: angle-by-angle comparison of the inner problem (drop-tangential family) with the drops:
O(1) slip (vapour minus liquid tangential velocity at r = R, R -> inf) and the 1/R flux on the vapour side and
averaged (mean removed). Prediction per angle: q [K (p_v1 - pi)/c_l^2 + dJ_side] + const.
Writes data/closure/angle_compare.json."""
import json
from math import exp
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
cl2 = 1 / 3 - 5.5 / 3 * (1 - exp(-2.2477)) * exp(-2.2477)
DL = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/drop_local.json"))}
out = []
for lam in (0.125, 0.25, 0.35):
    L4 = round(lam, 4); q = 2 * lam
    d = DL[L4]; FT = np.radians(d["theta_deg"])
    rows = json.load(open(ROOT / f"data/closure/curved2_{lam}.json"))["rows"]
    sl = {round(x["theta"], 6): x for x in json.load(open(ROOT / f"data/closure/slip_check_{lam}.json"))}
    th = np.array([x["theta"] for x in rows])
    K = np.array([x["K"] for x in rows]); pi = np.array([x["dp_v"] for x in rows])
    dJv = np.array([x["dJ_v"] for x in rows]); dJl = np.array([x["dJ_l"] for x in rows])
    pv1 = np.interp(th, FT, d["pv1"])
    # zero-mean constant: from the full profile (symmetric extension), as in the summaries
    g = np.linspace(0, np.pi / 4, 4001); t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]])
    ex = lambda v: np.interp(g, t, np.concatenate([v[::-1], v, v[::-1]]))  # noqa: E731
    Kg = ex(K); drive = ex(pv1 - pi)
    c = -np.trapezoid(Kg * drive, g) / np.trapezoid(Kg, g)
    avg = q * K * (pv1 - pi + c) / cl2
    pred_v = avg + q * dJv; pred_a = avg
    mean = lambda v: np.trapezoid(ex(v), g) / (np.pi / 4)  # noqa: E731
    pred_v -= mean(pred_v); pred_a -= mean(pred_a)
    mv = np.array(d["mv1"]); mv = np.interp(th, FT, mv - np.trapezoid(mv, FT) / (np.pi / 4))
    ma = np.interp(th, FT, d["m1"])
    slip_d = np.interp(th, FT, np.array(d["uv0"]) - np.array(d["ul0"]))
    slip_i = np.array([sl[round(x, 6)]["slip"] if round(x, 6) in sl else np.nan for x in th])
    print(f"Lambda {lam}")
    print("   deg | slip drop  inner | vapour-side m1 drop  pred | average m1 drop  pred")
    for i in range(len(th)):
        print(f"  {np.degrees(th[i]):5.1f} | {slip_d[i]:+.4f}  {slip_i[i]:+.4f} | {mv[i]:+.4f}  {pred_v[i]:+.4f} | {ma[i]:+.4f}  {pred_a[i]:+.4f}")
    out.append(dict(Lambda=lam, theta=th.tolist(), slip_drop=slip_d.tolist(), slip_inner=slip_i.tolist(), mv1_drop=mv.tolist(),
                    mv1_pred=pred_v.tolist(), m1_drop=ma.tolist(), m1_pred=pred_a.tolist()))
json.dump(out, open(ROOT / "data/closure/angle_compare.json", "w"), indent=1)
