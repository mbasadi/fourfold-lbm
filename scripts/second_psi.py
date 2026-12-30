"""Drops with the interaction function psi = exp(-1/rho) at G = -9.6 against the prediction from flat interfaces (theory/other_psi.py, stored before the runs).
Runs: scripts/symmetric_jobs.py (psi_*, with EXPINV=1), tau+ = 4, R = 20-90, four initial radii a quarter apart, held on a node. a4 of the density contour at the mean
of the two bulk densities; its limit for 1/R -> 0 is that of the equimolar surface. B: fit of third degree in 1/R through the means.
The mean over the four initial radii is the constant of a fit that also contains the first harmonic of the position of the interface between the lattice rows.
Errors: sampling (difference between this constant and the plain mean), truncation (without R = 20), box (0.10e-4 at R = 90, box 6R).
second_psi.py DIR -> data/closure/second_psi_drops.json; second_psi.py: report"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/closure/second_psi_drops.json"


def measure(path):
    from harmonics import amplitudes

    lam, R, k = re.match(r"psi_G-9.6_L([\d.]+)_R(\d+)_k(\d)", Path(path).stem).groups()
    return dict(G=-9.6, Lambda=float(lam), Rt=int(R), k=int(k), taup=4.0, **amplitudes(path))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with ProcessPoolExecutor(2) as ex:
            json.dump(list(ex.map(measure, sorted(Path(sys.argv[1]).glob("psi_*.bin")))), open(OUT, "w"), indent=1)
    V, P = json.load(open(OUT)), json.load(open(ROOT / "data/closure/other_psi.json"))
    Ls, Rs = sorted({v["Lambda"] for v in V}), sorted({v["Rt"] for v in V})
    for lam in Ls:
        R, a, e, e8 = [], [], [], []
        for t in Rs:
            v = sorted((o for o in V if (o["Lambda"], o["Rt"]) == (lam, t)), key=lambda o: o["k"])
            y, z = np.array([o["a4"] for o in v]), 2 * np.pi * np.array([o["R"] * (1 + o["a4"] + o["a8"]) for o in v])
            c = np.linalg.lstsq(np.stack([np.ones(len(y)), np.cos(z), np.sin(z)], 1), y, rcond=None)[0][0]
            R.append(np.mean([o["R"] for o in v])), a.append(c), e.append(abs(c - y.mean())), e8.append(np.mean([o["a8"] for o in v]))
        R, a, e, e8 = map(np.array, (R, a, e, e8))
        W = np.linalg.pinv(np.vander(1 / R, 4, increasing=True))[0]
        B, B2 = W @ a, np.polyfit(1 / R[1:], a[1:], 3)[-1]
        err = [np.sqrt(((W * e) ** 2).sum()), abs(B2 - B), 0.10e-4 * abs(W[-1])]
        p = [o["B"]["spline"] for o in P if o["G"] == -9.6 and abs(o["Lambda"] - lam) < 1e-6][0]
        print(f"Lambda {lam}: R {R.round(1)}, a4 {(a * 1e4).round(2)} +- {(e * 1e4).round(2)}, a8 {(e8 * 1e4).round(2)}; B {B * 1e4:.2f}({np.sqrt(np.sum(np.square(err))) * 1e4:.2f}) [sampling, truncation, box {np.round(np.array(err) * 1e4, 2)}], predicted {p * 1e4:.2f} (1e-4)")
