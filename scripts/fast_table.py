"""G = -5.8: large drops at tau+ = 1 against the limit of slow flow (table in the Supplemental Material). Change of a4 and of a4_eq + nu m/sigma.
Reads data/closure/symmetric_drops.json, reynolds_drops.json. Usage: fast_table.py"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "data/closure"
S, RE = json.load(open(D / "symmetric_drops.json")), json.load(open(D / "reynolds_drops.json"))
RS, NAME = (20, 30, 40, 60, 90), {0.1667: "$1/6$", 0.25: "$1/4$", 0.35: "$0.35$", 0.5: "$1/2$"}
for G in (-5.8, -5.5, -5.0):
    d, e, table = [], [], []
    for f in (f for f in S["fits"] if f["set"] == "slow" and f["G"] == G):
        row = []
        for i, R in enumerate(RS):
            v = [r for r in S["runs"] if (r["G"], r["Rt"], r["taup"]) == (G, R, 1.0) and abs(r["Lambda"] - f["Lambda"]) < 1e-3 and "stencil" not in r]
            Re = [x["Re"] for x in RE if (x["G"], x["R"], x["taup"]) == (G, R, 1.0) and abs(x["Lambda"] - f["Lambda"]) < 1e-3]
            a, s = np.mean([r["a4"] for r in v]) * 1e4, f["a4R"][i] / f["R"][i] * 1e4
            nm = np.mean([(r["m_l"] + r["m_v"]) / 2 + 0 for r in v]) / 6 / f["sigma"] * 1e4
            c = np.mean([r["a4_eq"] for r in v]) * 1e4 + nm - (f["aeqR"][i] / f["R"][i] + f["m"][i] / 6 / f["sigma"]) * 1e4
            row.append(f"${a:.1f}$ & ${s:.1f}$")
            d.append((R, a - s)), e.append((R, c))
            print(f"G {G} Lambda {f['Lambda']:.4f} R {R}: a4 {a:+.2f} slow {s:+.2f} change {a - s:+.2f} combination {c:+.2f} Re {Re[0]:.1f} n {len(v)}")
        table.append(NAME.get(round(f["Lambda"], 4), str(f["Lambda"])) + " & " + " & ".join(row) + r"\\")
    for lab, q in (("a4", d), ("a4_eq + nu m/sigma", e)):
        for lo, hi in ((20, 60), (90, 90)):
            w = [x for R, x in q if lo <= R <= hi]
            print(f"  {lab}, R {lo}-{hi}: {min(w):+.2f} to {max(w):+.2f}")
    if G == -5.8:
        print("\n".join(table))
