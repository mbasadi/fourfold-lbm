"""Summarize the (Lambda, R) map: per (Lambda, tau+, R target) fit a4 R = m + c cos(2 pi R) + s sin(2 pi R)
over the four radii (mean m, registration amplitude), and the convergence change since the snapshot."""

import json
import sys
from collections import defaultdict

import numpy as np

with open(sys.argv[1]) as fh:
    rows = [json.loads(line) for line in fh]
groups = defaultdict(list)
for r in rows:
    if "error" in r:
        print("ERROR", r["lam"], r["rt"], r["r0"], r["error"][:120])
        continue
    groups[(r["lam"], r["taup"], r["rt"])].append(r)
print(
    f"{'Lambda':>8} {'tau+':>5} {'R':>3} {'n':>2} {'mean a4R':>9} {'osc':>7} {'max|d|':>8} {'umax':>7} {'rho_v':>8}"
)
for (lam, tp, rt), g in sorted(groups.items()):
    R = np.array([x["Req"] for x in g])
    y = np.array([x["a4R"] for x in g])
    ys = np.array([x["a4R_snap"] for x in g])
    X = np.column_stack([np.ones_like(R), np.cos(2 * np.pi * R), np.sin(2 * np.pi * R)])
    co = np.linalg.lstsq(X, y, rcond=None)[0] if len(g) >= 3 else [y.mean(), 0, 0]
    print(
        f"{lam:8.4f} {tp:5.2f} {rt:3d} {len(g):2d} {co[0]:+9.4f} {np.hypot(co[1], co[2]):7.4f} {np.abs(y - ys).max():8.1e} {np.mean([x['umax'] for x in g]):7.4f} {np.mean([x['rho_v'] for x in g]):8.5f}"
    )
