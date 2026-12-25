"""Interface data of steady drops at three radii (box/R fixed ~4.9) and their extrapolation
q(R) = q0 + q1/R. Usage: size_extrap.py Lambda f13 f26 f39"""
import os

import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from interface_stress import conditions

lam = float(sys.argv[1]); files = sys.argv[2:]
keys = ["a4", "m_l", "m_v", "slip", "Rdm", "T4", "P4", "a4_bulk", "layer"]
tab = []
for f in files:
    L = int(round((Path(f).stat().st_size / 40) ** 0.5))
    R0 = L / 4.92
    o = conditions(f, L, win=(5, max(10, int(0.4 * R0))))
    o["slip"] = o["ut_v"] - o["ut_l"]; o["Rdm"] = o["R"] * (o["m_l"] - o["m_v"]) / 4
    o["layer"] = (4 * o["P4"] - o["T4"]) / (15 * 0.059)
    tab.append(o)
R = np.array([o["R"] for o in tab])
print(f"Lambda={lam}  R=" + " ".join(f"{r:.1f}" for r in R))
out = {}
for k in keys:
    y = np.array([o[k] for o in tab])
    X = np.column_stack([np.ones_like(R), 1 / R])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    c2 = np.polyfit(1 / R[1:], y[1:], 1)[::-1]  # two largest radii only
    out[k] = dict(values=y.tolist(), q0=c[0], q1=c[1], q0_big2=c2[0])
    print(f"  {k:8s} " + " ".join(f"{v:+.3e}" for v in y) + f"   q0={c[0]:+.3e} q1={c[1]:+.3e}  (q0 from R26,R39: {c2[0]:+.3e})")
import json
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles
json.dump(dict(Lambda=lam, R=R.tolist(), data=out), open(f"{WORK}/diag/extrap_{lam}.json", "w"), indent=1)
