"""Layer moment Z(theta) of the drop-like O(1) states (zero shear next to the interface, the drop's liquid
velocity U_l(theta) and through-flux J(theta)), and of the zero-flux static states for comparison.
A = -nu m1/sigma - Z4/sigma with m1 from data/closure/curved2_summary.json (vapour-pressure form).
Usage: cmoment_scan.py LAMBDA [...] -> data/closure/cmoment_<Lambda>.json"""
import json, sys
from pathlib import Path
import numpy as np
import cflat, cmoment, curved
ROOT = Path(__file__).resolve().parents[1]
for lam in map(float, sys.argv[1:]):
    q = 2 * lam
    S = json.load(open(ROOT / f"data/closure/curved_{lam}.json"))
    ot = {round(o["Lambda"], 4): o for o in json.load(open(ROOT / "data/closure/outer_tangential.json"))}[round(lam, 4)]
    U4 = ot["ut_l_inf"]
    rows = []
    for x in S["rows"]:
        th = x["theta"]
        if np.degrees(th) > 42:
            continue
        cv = curved.Curved(th, lam, q=q, L=128.0)
        fs, r, J, err = cv.member2(th, Jn0=x["Jhat"], Ul=U4 * np.sin(4 * th))
        o = cmoment.moment(fs, r, J)
        fs0 = cflat.CFanSlab(th, L=128.0, h=0.25, lam=lam, q=q)
        r0, J0, e0 = fs0.solve_static()
        o0 = cmoment.moment(fs0, r0, J0)
        rows.append(dict(theta=th, M=o["M"], sigma=o["sigma"], M_static=o0["M"], sigma_static=o0["sigma"], err=err))
        print(f"Lambda {lam} theta {np.degrees(th):6.2f}: drop-like M {o['M']:+.5f} sigma {o['sigma']:.5f} | static M {o0['M']:+.5f}", flush=True)
    json.dump(dict(Lambda=lam, rows=rows), open(ROOT / f"data/closure/cmoment_{lam}.json", "w"), indent=1)
