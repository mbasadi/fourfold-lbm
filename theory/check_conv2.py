"""Step 1a: convergence of the inner problem with the drop's tangential state (family2)."""
import json, sys
import numpy as np
import curved
NU = 1 / 6
lam, deg = float(sys.argv[1]), float(sys.argv[2])
q = 2 * lam
S = json.load(open(f"../data/closure/curved_{lam}.json"))
x = min(S["rows"], key=lambda r: abs(np.degrees(r["theta"]) - deg))
ot = {round(o["Lambda"], 4): o for o in json.load(open("../data/closure/outer_tangential.json"))}[round(lam, 4)]
U4, S4 = ot["ut_l_inf"], ot["Rsrt_l_inf"]
th = x["theta"]
for L, win, dth in ((128, 22, 2e-3), (160, 22, 2e-3), (128, 28, 2e-3), (128, 22, 5e-3), (160, 28, 5e-3)):
    cv = curved.Curved(th, lam, q=q, L=L, win=win, dth=dth)
    cv.family2(Jn0=x["Jhat"], Ufun=lambda t: U4 * np.sin(4 * t))
    rl = cv.plateau_l(cv.fs, cv.r0)
    cv.shear_slope_l = S4 * np.sin(4 * th) / (rl * NU) + U4 * np.sin(4 * th)
    o = cv.solve()
    print(f"Lambda {lam} theta {np.degrees(th):.2f} L {L} win {win} dth {dth}: Gamma {o['d_rho_l']:.4f} dp_v {o['dp_v']:.5f} "
          f"laplace {o['laplace']:.4f} dJ_l {o['dJn_l']:+.4f}", flush=True)
