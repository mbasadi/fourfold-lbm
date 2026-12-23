"""Fit map2 (variants of G and force stencil): per variant and Lambda, mean a4 R at each R
(registration oscillation removed, unconverged runs excluded), then a4 R = A + B R. Compare the zero
of B with the flat-interface prediction recorded in data/predict_B.json.
Usage: map2_fit.py data/map2/map.jsonl [out.json]"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TOL = 2e-3
with open(sys.argv[1]) as fh:
    rows = [json.loads(line) for line in fh]
pred = json.loads(
    (Path(__file__).resolve().parents[1] / "data" / "predict_B.json").read_text()
)
groups = defaultdict(list)
for r in rows:
    if "error" in r:
        print("ERROR", r.get("variant"), r["lam"], r["rt"], r["r0"], r["error"][:100])
        continue
    if abs(r["a4R"] - r["a4R_snap"]) < TOL:
        groups[(r["variant"], r["lam"], r["rt"])].append(r)
means = {}
for key, g in groups.items():
    R = np.array([x["Req"] for x in g])
    y = np.array([x["a4R"] for x in g])
    X = np.column_stack([np.ones_like(R), np.cos(2 * np.pi * R), np.sin(2 * np.pi * R)])
    m = np.linalg.lstsq(X, y, rcond=None)[0][0] if len(g) >= 3 else y.mean()
    means[key] = (float(R.mean()), float(m), len(g))
out = {}
for var in sorted({k[0] for k in means}):
    out[var] = {}
    lams = sorted({k[1] for k in means if k[0] == var})
    Bs = []
    print(f"\n{var}: predicted Lambda* = {pred[var]['Lambda_star']:.3f}")
    for lam in lams:
        pts = sorted(
            (v[0], v[1], v[2]) for k, v in means.items() if k[0] == var and k[1] == lam
        )
        R, m, n = np.array(pts).T
        b, a = np.polyfit(R, m, 1)
        rms = float(np.sqrt(np.mean((m - (a + b * R)) ** 2)))
        Bs.append(b)
        out[var][lam] = {
            "R": R.tolist(),
            "mean_a4R": m.tolist(),
            "n": n.tolist(),
            "A": a,
            "B": b,
            "rms": rms,
        }
        print(
            f"  Lambda={lam:.4f}: mean a4R "
            + " ".join(f"{x:+.4f}" for x in m)
            + f"  (n={n.astype(int).tolist()})  A={a:+.4f} B={b:+.2e} rms={rms:.4f}"
        )
    Bs = np.array(Bs)
    k = np.where(np.diff(np.sign(Bs)))[0]
    z = (
        float(
            lams[k[0]]
            + (lams[k[0] + 1] - lams[k[0]]) * (-Bs[k[0]]) / (Bs[k[0] + 1] - Bs[k[0]])
        )
        if len(k)
        else None
    )
    out[var]["Lambda_star_measured"] = z
    print(f"  measured Lambda* (zero of B) = {z}")
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(
        json.dumps(
            {v: {str(k): x for k, x in d.items()} for v, d in out.items()}, indent=1
        )
    )
