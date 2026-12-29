"""Repeat of the small-drop maps with drops held on a lattice node (solver/sc2d_sym.c): every run converges, none is
excluded, and four initial radii a quarter apart sample the lattice offsets evenly. Compares A, B and the zero of B
(linear fits of a4 R in R, as for the maps) with data/map1 and data/map2.
Usage: symmetric_map.py [DIR]  (fields DIR/map_G<G>_L<Lambda>_R<R>_k<k>.bin) -> data/closure/symmetric_map.json"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
OUT = ROOT / "data/closure/symmetric_map.json"
BOX = {13: 64, 20: 96, 26: 128, 40: 192}
if len(sys.argv) > 1:
    import an
    runs = []
    for f in sorted(Path(sys.argv[1]).glob("map_*.bin")):
        G, lam, rt, k = re.match(r"map_G(-?[\d.]+)_L([\d.]+)_R(\d+)_k(\d)", f.stem).groups()
        o = an.measure(an.load(str(f), BOX[int(rt)])[0])
        runs.append(dict(G=float(G), Lambda=float(lam), Rt=int(rt), k=int(k), R=o["Req"], a4R=o["a4"] * o["Req"]))
    json.dump(dict(runs=runs), open(OUT, "w"), indent=0)
runs = json.load(open(OUT))["runs"]
p1 = json.load(open(ROOT / "data/paper_numbers.json"))["map1"]  # scripts/paper_figures.py
old = {"-5.5": {float(k): (p1["A"][k], p1["B"][k]) for k in p1["B"]}}
m2 = json.load(open(ROOT / "data/map2/fit_with_map3.json"))
for g in ("-5.0", "-5.8"):
    old[g] = {float(k): (v["A"], v["B"], v["R"], v["mean_a4R"]) for k, v in m2[f"G{g}"].items() if k[0].isdigit()}
zeros, fits = {}, []
for G in sorted({r["G"] for r in runs}):
    Ls, Bs = [], []
    for lam in sorted({r["Lambda"] for r in runs if r["G"] == G}):
        g = defaultdict(list)
        for r in runs:
            if (r["G"], r["Lambda"]) == (G, lam):
                g[r["Rt"]].append((r["R"], r["a4R"]))
        R, y = np.array([np.mean(g[t], 0) for t in sorted(g)]).T
        B, A = np.polyfit(R, y, 1)
        res = np.abs(y - np.polyval((B, A), R)).max()
        res2 = np.abs(y - np.polyval(np.polyfit(R**2, y, 1), R**2)).max()
        o = min(old[f"{G:.1f}"], key=lambda q: abs(q - lam)); O = old[f"{G:.1f}"][o] if abs(o - lam) < 1e-3 else None
        fits.append(dict(G=G, Lambda=lam, A=A, B=B, resid=res, resid_R2=res2, R=R.tolist(), a4R=y.tolist()))
        Ls.append(lam); Bs.append(B)
        print(f"G {G} L {lam:.4f} A {A:.4f} B {B*1e4:+6.1f} resid {res:.1e} (R^2 law {res2:.1e})" + (f" | map A {O[0]:.4f} B {O[1]*1e4:+6.1f}  dB {(B-O[1])*1e4:+.1f}" if O else ""))
    Ls, Bs = np.array(Ls), np.array(Bs); i = np.where(np.sign(Bs[:-1]) != np.sign(Bs[1:]))[0][0]
    zeros[str(G)] = float(Ls[i] - Bs[i] * (Ls[i + 1] - Ls[i]) / (Bs[i + 1] - Bs[i])); print("zero", G, zeros[str(G)])
json.dump(dict(runs=runs, fits=fits, zeros=zeros), open(OUT, "w"), indent=0)
