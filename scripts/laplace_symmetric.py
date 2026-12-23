"""Laplace coefficient R Dp of the node-centred large drops at G = -5.8 and -5.0 (tau+ = 1), extrapolated linearly in
1/R, against the virial tension used in the paper. Usage: laplace_symmetric.py DIR -> data/closure/laplace_symmetric.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
runs = [r for r in json.load(open(ROOT / "data/closure/symmetric_drops.json"))["runs"] if r["taup"] == 1.0 and r["G"] != -5.5]
out = []
for G, lam in sorted({(r["G"], r["Lambda"]) for r in runs}):
    X = []
    for t in (20, 30, 40, 60):
        v = []
        for r in [r for r in runs if (r["G"], r["Lambda"], r["Rt"]) == (G, lam, t)]:
            L = 8 * t
            rho = np.fromfile(Path(sys.argv[1]) / f"G{G}_L{lam:g}_R{t}_k{r['k']}.bin", count=L * L).reshape(L, L)
            p = rho / 3 + G * (1 - np.exp(-rho)) ** 2 / 6
            y, x = np.indices(rho.shape)
            d = np.hypot(x - L / 2, y - L / 2)
            v.append((r["R"], r["R"] * (p[d < 4].mean() - p[(d > 0.42 * L) & (d < 0.48 * L)].mean())))
        X.append(np.mean(v, 0))
    R, s = np.array(X).T
    b, a = np.polyfit(1 / R, s, 1)
    out.append(dict(G=G, Lambda=lam, R=R.tolist(), RDp=s.tolist(), limit=a, slope=b))
    print(f"G {G} L {lam:.4f} R Dp {s.round(5)} limit {a:.5f} slope {b:+.3f}")
json.dump(out, open(ROOT / "data/closure/laplace_symmetric.json", "w"), indent=1)
