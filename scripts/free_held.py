"""Free against held large drops (G = -5.5, tau+ = 1, R = 20-60, boxes 8R, four initial radii): position of the free drops on
the lattice, difference in a4 of each run, and difference in B with the lattice-offset term removed from both sets.
Reads data/closure/centres.json, symmetric_drops.json, bigbox2_corrected.json. Usage: free_held.py"""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data/closure"
free, fits = json.load(open(D / "centres.json")), json.load(open(D / "bigbox2_corrected.json"))["rows"]
S = json.load(open(D / "symmetric_drops.json"))
same = lambda a, b: abs(a["Lambda"] - b["Lambda"]) < 2e-3  # noqa: E731
held = [r for r in S["runs"] if r["G"] == -5.5 and r["taup"] == 1.0]
d = {"node": [], "cell center": []}
for c in free:
    h, = [r for r in held if same(r, c) and (r["Rt"], r["k"]) == (c["Rt"], c["k"])]
    d["node" if max(abs(c["cx"]), abs(c["cy"])) < 0.01 else "cell center"].append((c["a4R"] / c["Req"] - h["a4"]) * 1e4)
for k, v in d.items():
    print(f"{k}: {len(v)} drops, a4(free) - a4(held) from {min(v):+.3f} to {max(v):+.3f} (1e-4)")
for f in fits:
    h, = [x for x in S["fits"] if x["set"] == "tau1" and x["G"] == -5.5 and same(x, f)]
    print(f"Lambda {f['Lambda']}: B(free) - B(held) = {(f['B_lin'] - h['B_lin']) * 1e4:+.2f} (linear), {(f['B_quad'] - h['B_quad']) * 1e4:+.2f} (quadratic) (1e-4)")
