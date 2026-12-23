"""Summary of the curved inner problem (data/closure/curved_<Lambda>.json): drops the points that fail the
Laplace check (pressure jump per unit curvature off the flat tension by more than 5 %), extends the
profiles to [0, 45 deg] by the mirror symmetries theta -> -theta and theta -> pi/2 - theta, and computes
    rho_l1 = <K Gamma>/<K>,  m1 = q [K (rho_l1 - Gamma)]_4,  and A_flux = -nu m1 / sigma,
compared with the large drops (data/closure/feedback.json, bigbox2_summary.json).
Writes data/closure/curved_summary.json."""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NU, SIGMA = 1 / 6, 0.059


def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]])
    w = np.concatenate([v[::-1], v, v[::-1]])
    o = np.argsort(t)
    return t[o], w[o]


def avg(th, v):
    t, w = ext(th, v)
    g = np.linspace(0, np.pi / 4, 4001)
    return np.trapezoid(np.interp(g, t, w), g) / (np.pi / 4)


def amp4(th, v):
    t, w = ext(th, v)
    g = np.linspace(0, np.pi / 4, 4001)
    return 2 * np.trapezoid(np.interp(g, t, w) * np.cos(4 * g), g) / (np.pi / 4)


fb = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/feedback.json"))}
out = []
for f in sorted(glob.glob(str(ROOT / "data/closure/curved_0.*.json"))):
    S = json.load(open(f))
    lam = S["Lambda"]
    q = 2 * lam
    rows = [x for x in S["rows"] if abs(x["laplace_static"] / 0.0635 - 1) < 0.08 and abs(x["laplace_flux"] / 0.0635 - 1) < 0.08]
    dropped = [round(np.degrees(x["theta"]), 2) for x in S["rows"] if x not in rows]
    th = np.array([x["theta"] for x in rows])
    K = np.array([x["K"] for x in rows])
    res = dict(Lambda=lam, dropped_deg=dropped, m4_O1=q * amp4(th, np.array([x["Jhat"] for x in rows])))
    for fam in ("static", "flux"):
        Gm = np.array([x[f"Gamma_{fam}"] for x in rows])
        rl1 = avg(th, K * Gm) / avg(th, K)
        m1 = q * amp4(th, K * (rl1 - Gm))
        res[f"rho_l1_{fam}"] = rl1
        res[f"Gamma0_{fam}"] = avg(th, Gm)
        res[f"Gamma4_{fam}"] = amp4(th, Gm)
        res[f"m1_{fam}"] = m1
        res[f"A_flux_{fam}"] = -NU * m1 / SIGMA
    d = fb.get(round(lam, 4))
    if d:
        res["m1_drops"] = d["m1_meas"]
        res["m1_feedback"] = d["m1_feedback_thermo"]
        res["drho_l_drops"] = d["drl_dinvR"]
        res["m1_pred_total"] = res["m1_flux"] + d["m1_feedback_thermo"]
    out.append(res)
    print(f"Lambda {lam}: dropped {dropped}; rho_l1 static {res['rho_l1_static']:.4f} flux {res['rho_l1_flux']:.4f} "
          f"(drops {res.get('drho_l_drops', np.nan):.3f}); Gamma4 {res['Gamma4_static']:+.4f} / {res['Gamma4_flux']:+.4f}; "
          f"m1 static {res['m1_static']:+.4f} flux {res['m1_flux']:+.4f} + feedback {res.get('m1_feedback', np.nan):+.4f} "
          f"= {res.get('m1_pred_total', np.nan):+.4f}  vs drops {res.get('m1_drops', np.nan):+.4f}")
json.dump(out, open(ROOT / "data/closure/curved_summary.json", "w"), indent=1)
