"""Curved inner problem with the drop's tangential state (zero-shear family carrying the drop's liquid velocity
U_l(theta) and through-flux J(theta); the drop's 1/R liquid-side shear imposed). Uses rho*, K, J from
data/closure/curved_<Lambda>.json and the drop's tangential data from data/closure/outer_tangential.json.
Usage: curved_scan2.py LAMBDA [...]  -> data/closure/curved2_<Lambda>.json"""
import json, sys
from pathlib import Path
import numpy as np
import curved, os
FAM3 = os.environ.get('FAM3') == '1'
TAG = 'f3' if FAM3 else ''
ROOT = Path(__file__).resolve().parents[1]
NU = 1 / 6
for lam in map(float, sys.argv[1:]):
    q = 2 * lam
    S = json.load(open(ROOT / f"data/closure/curved_{lam}.json"))
    ot = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/outer_tangential.json"))}[round(lam, 4)]
    U4, S4 = ot["ut_l_inf"], ot["Rsrt_l_inf"]
    rows = []
    for x in S["rows"]:
        th = x["theta"]
        if np.degrees(th) > 42:
            continue
        cv = curved.Curved(th, lam, q=q); cv.fam3 = FAM3
        cv.family2(Jn0=x["Jhat"], Ufun=lambda t: U4 * np.sin(4 * t))
        rl = cv.plateau_l(cv.fs, cv.r0)
        cv.shear_slope_l = S4 * np.sin(4 * th) / (rl * NU) + U4 * np.sin(4 * th)
        o = cv.solve()
        row = dict(theta=th, K=x["K"], Jhat=x["Jhat"], rho_star=x["rho_star"], Gamma=o["d_rho_l"], dp_v=o["dp_v"],
                   laplace=o["laplace"], dJ_l=o["dJn_l"], dJ_v=o["dJn_v"], resid=o["lin_resid"], family_err=cv.family_err)
        rows.append(row)
        print(f"Lambda {lam} theta {np.degrees(th):6.2f}: Gamma {row['Gamma']:.4f} laplace {row['laplace']:.4f} "
              f"dJ_l {row['dJ_l']:+.4f} dJ_v {row['dJ_v']:+.4f} (old Gamma {x['Gamma_flux']:.4f})", flush=True)
    json.dump(dict(Lambda=lam, rows=rows), open(ROOT / f"data/closure/curved2{TAG}_{lam}.json", "w"), indent=1)
