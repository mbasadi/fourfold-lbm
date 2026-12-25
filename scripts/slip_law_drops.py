"""Slip law on the drops at finite R: slip(R) = V_v - V_l from the Stokes fits (windows as in interface_stress.conditions)
against the zero-shear flat slip s4 plus a curvature part and a slip length times the vapour shear:
   slip - s4 = c1/R - ell dV_v/dr.   Fit (c1, ell) per Lambda; inner problem (Lambda 1/4): ell ~ 3.75, c1 ~ 0.055.
Uses the cached ring profiles $FOURFOLD_WORK/prof/ob_*.npz. -> data/closure/slip_law_drops.json"""
import os

import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "theory"))
from interface_stress import BASIS, fit_phase  # noqa: E402
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles
NU = 1 / 6
o1 = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/o1_outer.json"))}
def dV(c, pw, R, mu, h=1e-4):
    return sum(ci * (BASIS[k][1](R + h, mu) - BASIS[k][1](R - h, mu)) / (2 * h) for ci, k in zip(c, pw))
out = []
for lam in ("0.125", "0.1667", "0.25", "0.35"):
    rows = []
    for Rt in (20, 30, 40, 60):
        acc = []
        for k in range(4):
            z = np.load(f"{WORK}/prof/ob_{lam}_{Rt}_{k}.npz"); t = z["t"]; R = float(z["R"])
            r, rho, jr4, ut4 = t[:, 0], t[:, 1], t[:, 4], t[:, 5]
            res = {}
            for name, sel, pw in (("l", (r >= 4) & (r <= R - 5), (4, 6)), ("v", (r >= R + 5) & (r <= R + 14), (-4, -2))):
                c, rel = fit_phase(r[sel], jr4[sel] / rho[sel], ut4[sel], pw); mu = rho[sel].mean() * NU
                res[name] = (sum(ci * BASIS[kk][1](R, mu) for ci, kk in zip(c, pw)), dV(c, pw, R, mu))
            acc.append((R, res["l"][0], res["v"][0], res["v"][1], res["l"][1]))
        rows.append(np.mean(acc, axis=0))
    A = np.array(rows); R, Vl, Vv, dVv, dVl = A.T; s4 = o1[round(float(lam), 4)]["s4"]
    y = (Vv - Vl) - s4
    X = np.c_[1 / R, -dVv]; (c1, ell), *_ = np.linalg.lstsq(X, y, rcond=None)
    X2 = np.c_[1 / R, -dVv, -dVl]; c2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    pred_inner = 0.055 / R - 3.75 * dVv
    out.append(dict(Lambda=float(lam), R=R.tolist(), slip=(Vv - Vl).tolist(), s4=s4, dVv=dVv.tolist(), dVl=dVl.tolist(), c1=c1, ell=ell,
                    fit_resid=float(np.abs(X @ [c1, ell] - y).max()), with_liquid=c2.tolist()))
    print(f"Lambda {lam}: slip {np.round((Vv - Vl) * 1e3, 2)} e-3, s4 {s4 * 1e3:+.2f}e-3; R dV_v/dr {np.round(R * dVv, 3)}; R dV_l/dr {np.round(R * dVl, 4)}")
    print(f"   fit slip - s4 = c1/R - ell dV_v/dr: c1 {c1:+.3f}, ell {ell:.2f} (max resid {out[-1]['fit_resid'] * 1e3:.2f}e-3) | "
          f"inner-problem law (ell 3.75, c1 0.055) misses by {np.round((pred_inner - y) * 1e3, 2)} e-3 | with liquid shear: {np.round(c2, 2)}")
json.dump(out, open(ROOT / "data/closure/slip_law_drops.json", "w"), indent=1)
