"""Fit the (Lambda, R) map: per Lambda (tau+ = 1), mean a4 R over the four radii at each R target
(registration oscillation removed), then a4 R = A + B R^2 and, for comparison, A + B' R.
Usage: map_fit.py map.jsonl [out.json]"""

import json
import sys
from collections import defaultdict

import numpy as np

with open(sys.argv[1]) as fh:
    rows = [json.loads(line) for line in fh]
groups = defaultdict(list)
for r in rows:
    if "error" not in r:
        groups[(r["lam"], r["taup"], r["rt"])].append(r)
means = {}
TOL = (
    2e-3  # runs whose a4 R moved more than this over the last quarter are not converged
)
for key, g0 in groups.items():
    g = [x for x in g0 if abs(x["a4R"] - x["a4R_snap"]) < TOL]
    if not g:
        continue
    R = np.array([x["Req"] for x in g])
    y = np.array([x["a4R"] for x in g])
    X = np.column_stack([np.ones_like(R), np.cos(2 * np.pi * R), np.sin(2 * np.pi * R)])
    co = np.linalg.lstsq(X, y, rcond=None)[0] if len(g) >= 3 else [y.mean(), 0, 0]
    conv = max(abs(x["a4R"] - x["a4R_snap"]) for x in g)
    means[key] = {
        "n": len(g),
        "n_all": len(g0),
        "R": float(R.mean()),
        "m": float(co[0]),
        "osc": float(np.hypot(co[1], co[2])),
        "conv": float(conv),
        "rho_v": float(np.mean([x["rho_v"] for x in g])),
    }
out = {}
print(
    f"{'Lambda':>8} | "
    + " | ".join(f"R~{rt:<3d}" for rt in (13, 20, 26, 40))
    + " |       A        B (R^2)   rms   |  A'       B' (R)    rms"
)
for lam in sorted({k[0] for k in means}):
    pts = sorted(
        (v["R"], v["m"]) for k, v in means.items() if k[0] == lam and k[1] == 1.0
    )
    if len(pts) < 2:
        continue
    R, m = np.array(pts).T
    c2, res2 = np.polyfit(R**2, m, 1, full=True)[:2]
    c1, res1 = np.polyfit(R, m, 1, full=True)[:2]
    rms2 = float(np.sqrt(res2[0] / len(R))) if len(res2) else 0.0
    rms1 = float(np.sqrt(res1[0] / len(R))) if len(res1) else 0.0
    out[lam] = {
        "R": R.tolist(),
        "mean_a4R": m.tolist(),
        "A": c2[1],
        "B": c2[0],
        "rms_R2": rms2,
        "A_lin": c1[1],
        "B_lin": c1[0],
        "rms_R": rms1,
    }
    cells = " | ".join(f"{v:+.4f}" for v in m)
    print(
        f"{lam:8.4f} | {cells} | {c2[1]:+.4f} {c2[0]:+.2e} {rms2:.4f} | {c1[1]:+.4f} {c1[0]:+.2e} {rms1:.4f}"
    )
dropped = sum(v["n_all"] - v["n"] for v in means.values())
print(
    f"runs excluded as not converged (|change over last quarter| > {TOL}): {dropped} of {sum(v['n_all'] for v in means.values())}"
)
for (lam, tp, rt), v in sorted(means.items()):
    if tp != 1.0:
        ref = means.get((lam, 1.0, rt))
        print(
            f"Lambda-only check Lambda={lam} R~{rt}: tau+=1: {ref['m'] if ref else float('nan'):+.4f}  tau+={tp}: {v['m']:+.4f}"
        )
if len(sys.argv) > 2:
    with open(sys.argv[2], "w") as fh:
        json.dump({str(k): v for k, v in out.items()}, fh, indent=1)
