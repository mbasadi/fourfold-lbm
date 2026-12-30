"""Large drops at tau+ = 1 against the limit of slow flow: change of a4 and of a4_eq + nu m/sigma caused by inertia, and the table for G = -5.8 in the
Supplemental Material. Both sides use the same initial radii, and the lattice-offset term is removed from every run (corrected() of
scripts/symmetric_drops.py). The slow-flow limit comes from tau+ = 2 and 4 for G = -5.8; for G = -5.5 and -5.0 the change is 9/8 of that between tau+ = 1 and 2.
G = -5.8, Lambda = 1/2, R = 90: one of the two drops at tau+ = 1 never becomes steady and is left out.
Reads data/closure/symmetric_drops.json, reynolds_drops.json. Usage: fast_table.py"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from symmetric_drops import corrected  # noqa: E402

D = ROOT / "data/closure"
C = {(r["taup"], r["G"], round(r["Lambda"], 4), r["Rt"], r["k"]): (corrected(r) * 1e4, r) for r in json.load(open(D / "symmetric_drops.json"))["runs"]}
RE = {(x["G"], round(x["Lambda"], 3), x["R"], x["taup"]): x["Re"] for x in json.load(open(D / "reynolds_drops.json"))}
RS, NAME = (20, 30, 40, 60, 90), {0.1667: "$1/6$", 0.25: "$1/4$", 0.35: "$0.35$", 0.5: "$1/2$"}


def unsteady(G, lam, R, k):
    """the drop that does not become steady: its amplitude is far from that of the same drop in slow flow"""
    return (G, lam, R) == (-5.8, 0.5, 90) and abs(C[1.0, G, lam, R, k][0][1] - C[2.0, G, lam, R, k][0][1]) > 10


for G in (-5.8, -5.5, -5.0):
    rows, table = [], []
    for lam in sorted({k[2] for k in C if k[1] == G and k[0] == 1.0}):
        line = []
        for R in RS:
            ks = [k for k in range(4) if all((t, G, lam, R, k) in C for t in ((1.0, 2.0, 4.0) if G == -5.8 else (1.0, 2.0)))]
            bad = [k for k in ks if unsteady(G, lam, R, k)]
            ks = [k for k in ks if k not in bad]
            if not ks:
                continue
            y1, y2 = (np.array([C[t, G, lam, R, k][0] for k in ks]) for t in (1.0, 2.0))
            slow = y2 - 49 / 40 * (y2 - np.array([C[4.0, G, lam, R, k][0] for k in ks])) if G == -5.8 else y2 - (y1 - y2) / 8
            d = (y1 - slow).mean(0)
            rows.append((R, lam, d[1], d[3]))
            line.append(f"${y1.mean(0)[1]:.1f}$ & ${slow.mean(0)[1]:.1f}$")
            print(f"G {G} Lambda {lam} R {R}: n {len(ks)} (left out {bad}) a4 {y1.mean(0)[1]:+.2f}, slow {slow.mean(0)[1]:+.2f}, change {d[1]:+.2f}, of a4_eq + nu m/sigma {d[3]:+.2f}, Re {RE.get((G, round(lam, 3), R, 1.0), float('nan')):.1f}")
        table.append(NAME.get(lam, str(lam)) + " & " + " & ".join(line) + r"\\")
    for lo, hi in ((20, 60), (90, 90)):
        for j, lab in ((2, "a4"), (3, "a4_eq + nu m/sigma")):
            v = [r[j] for r in rows if lo <= r[0] <= hi]
            print(f"  {lab}, R {lo}-{hi}: {min(v):+.2f} to {max(v):+.2f}")
    if G == -5.8:
        print("\n".join(table))
