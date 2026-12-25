"""Spheres: predicted c4 (theory/closure3d_full.py) against the size-independent part of c4 R measured on spheres of
R = 13 and 20. -> data/closure/closure3d_full_summary.json"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "data/closure"
old = json.load(open(D / "closure3d_full_summary.json"))
L, B = old["Lambda"], np.array(old["B"])  # measured: slopes of c4 R in R
P = {round(o["pass2"]["Lambda"], 4): o["pass2"] for f in sorted(D.glob("closure3d_full_[0-9]*.json")) for o in json.load(open(f))}
c = np.array([P[x]["c4"] for x in L])
f = np.array([P[x]["c4_flux_only"] for x in L])
i = np.where((c[:-1] < 0) & (c[1:] > 0))[0][0]
zero = float(L[i] - c[i] * (L[i + 1] - L[i]) / (c[i + 1] - c[i]))
reg = lambda x: (*np.polyfit(x, B, 1), float((B - np.polyval(np.polyfit(x, B, 1), x)).std()))  # noqa: E731
print("c4 pred (1e-4)", (c * 1e4).round(2), "measured", (B * 1e4).round(2), "zero", round(zero, 3))
print("regression on full prediction: slope %.3f offset %.2fe-4 rms %.1e" % (reg(c)[0], reg(c)[1] * 1e4, reg(c)[2]), "| flux only: slope %.3f offset %.2fe-4 rms %.1e" % (reg(f)[0], reg(f)[1] * 1e4, reg(f)[2]))
for k in ("flux", "T4", "slip", "inplane"):
    print(k, [round(P[x]["terms"][k] * 1e4, 2) for x in L])
print("T4", [f"{P[x]['T4']:.2e}" for x in L], "tau", [f"{P[x]['tau']:.2e}" for x in L], "t_l", [round(P[x]["tl_used"], 5) for x in L], "resid", [f"{P[x]['DH_fit_resid']:.1e}" for x in L])
json.dump(dict(Lambda=L, B=B.tolist(), c4_pred=c.tolist(), c4_flux_only=f.tolist(), zero_pred=zero, slope=float(reg(c)[0]), offset=float(reg(c)[1]), rms=reg(c)[2],
               terms={str(x): P[x]["terms"] for x in L}), open(D / "closure3d_full_summary.json", "w"), indent=1)
