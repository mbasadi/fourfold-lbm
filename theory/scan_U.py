"""T1: response of the inner prediction to the drop's liquid tangential velocity: curved2 scan with U_l scaled.
Usage: scan_U.py LAMBDA SCALE -> data/closure/curved2U_<Lambda>_<scale>.json"""
import json, sys
from pathlib import Path
import numpy as np
import curved
ROOT = Path(__file__).resolve().parents[1]; NU = 1 / 6
lam, sc = float(sys.argv[1]), float(sys.argv[2]); q = 2 * lam
S = json.load(open(ROOT / f"data/closure/curved_{lam}.json"))
ot = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/outer_tangential.json"))}[round(lam, 4)]
U4, S4 = sc * ot["ut_l_inf"], ot["Rsrt_l_inf"]
rows = []
import os
SUB = os.environ.get("ANGLES")
for i, x in enumerate(S["rows"]):
    if SUB is not None and str(i) not in SUB.split(","):
        continue
    th = x["theta"]
    if np.degrees(th) > 42: continue
    cv = curved.Curved(th, lam, q=q); cv.family2(Jn0=x["Jhat"], Ufun=lambda t: U4 * np.sin(4 * t))
    rl = cv.plateau_l(cv.fs, cv.r0); cv.shear_slope_l = S4 * np.sin(4 * th) / (rl * NU) + U4 * np.sin(4 * th)
    o = cv.solve()
    rows.append(dict(theta=th, K=x["K"], Jhat=x["Jhat"], Gamma=o["d_rho_l"], dp_v=o["dp_v"], laplace=o["laplace"],
                     dJ_l=o["dJn_l"], dJ_v=o["dJn_v"], ut1_l=o["ut_slope_l"], ut1_v=o["ut_slope_v"]))
    print(f"scale {sc} theta {np.degrees(th):5.1f}: Gamma {o['d_rho_l']:.4f} dp_v {o['dp_v']:.5f}", flush=True)
json.dump(dict(Lambda=lam, scale=sc, rows=rows), open(ROOT / f"data/closure/curved2U_{lam}_{sc}.json", "w"), indent=1)
