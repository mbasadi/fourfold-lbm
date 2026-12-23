"""Inner problem for a bubble: orientation theta + pi (liquid -> vapour normal pointing inward), family carrying the
bubble's own liquid tangential velocity (code frame: U = -V_b sin 4theta) and the closure flux. Physical first-order
fields are those of the code with kappa_code = -1/R. Usage: curved_scan_bubble.py LAMBDA V_b -> data/closure/curved_bubble_<Lambda>.json"""
import json, sys
from pathlib import Path
import numpy as np
import curved, os
FAM3 = os.environ.get('FAM3') == '1'
TAG = ('f3' if FAM3 else '') + os.environ.get('SUFFIX', '')
ROOT = Path(__file__).resolve().parents[1]
NU = 1 / 6
lam, Vb = float(sys.argv[1]), float(sys.argv[2]); q = 2 * lam
S = json.load(open(ROOT / f"data/closure/curved_{lam}.json"))
Uc = -Vb
rows = []
SUB = os.environ.get("ANGLES")
for i, x in enumerate(S["rows"]):
    if SUB is not None and str(i) not in SUB.split(","):
        continue
    th = x["theta"]
    if np.degrees(th) > 42:
        continue
    thc = th + np.pi
    cv = curved.Curved(thc, lam, q=q); cv.fam3 = FAM3
    cv.family2(Jn0=x["Jhat"], Ufun=lambda t: Uc * np.sin(4 * t))
    rl = cv.plateau_l(cv.fs, cv.r0)
    cv.shear_slope_l = Uc * np.sin(4 * thc)   # shear of the liquid next to the bubble: small; translation-like part only
    o = cv.solve()
    rows.append(dict(theta=th, K=x["K"], Jhat=x["Jhat"], Gamma=o["d_rho_l"], dp_v=o["dp_v"], laplace=o["laplace"], dJ_l=o["dJn_l"], dJ_v=o["dJn_v"]))
    print(f"bubble Lambda {lam} theta {np.degrees(th):5.1f}: Gamma_code {o['d_rho_l']:.4f} dp_v {o['dp_v']:+.4f} laplace {o['laplace']:.4f} dJ_l {o['dJn_l']:+.4f}", flush=True)
json.dump(dict(Lambda=lam, V_b=Vb, rows=rows), open(ROOT / f"data/closure/curved_bubble{TAG}_{lam}.json", "w"), indent=1)
