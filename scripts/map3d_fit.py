"""Fit the 3D sphere map: per Lambda, mean c4 R at each R target (registration oscillation removed
when >= 3 converged radii, unconverged runs excluded), then c4 R = A + B R. Compare the zero of B
with the flat-interface prediction recorded before the runs ((1,1,0) 0.245, (2,1,0) 0.272,
(1,1,1) 0.328). Usage: map3d_fit.py data/map3d/map.jsonl [out.json]"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TOL = 2e-3
with open(sys.argv[1]) as fh:
    rows = [json.loads(line) for line in fh]
groups, dropped = defaultdict(list), 0
for r in rows:
    if "error" in r:
        print("ERROR", r["lam"], r["rt"], r["r0"], r["error"][:100])
        continue
    if abs(r["c4R"] - r["c4R_snap"]) < TOL:
        groups[(r["lam"], r["rt"])].append(r)
    else:
        dropped += 1
print(f"{len(rows)} runs, {dropped} excluded as not converged")
means = {}
for key, g in groups.items():
    R = np.array([x["Req"] for x in g])
    y = np.array([x["c4R"] for x in g])
    X = np.column_stack([np.ones_like(R), np.cos(2 * np.pi * R), np.sin(2 * np.pi * R)])
    co = np.linalg.lstsq(X, y, rcond=None)[0] if len(g) >= 3 else [y.mean(), 0, 0]
    means[key] = {
        "R": float(R.mean()),
        "m": float(co[0]),
        "osc": float(np.hypot(co[1], co[2])),
        "n": len(g),
        "spread": float(y.std()),
    }
out = {}
Bs, lams = [], sorted({k[0] for k in means})
for lam in lams:
    pts = sorted((v["R"], v["m"]) for k, v in means.items() if k[0] == lam)
    R, m = np.array(pts).T
    b, a = np.polyfit(R, m, 1) if len(R) > 1 else (np.nan, m[0])
    Bs.append(b)
    out[lam] = {
        "R": R.tolist(),
        "mean_c4R": m.tolist(),
        "A": a,
        "B": b,
        "n": [
            means[(lam, rt)]["n"] for rt in sorted({k[1] for k in means if k[0] == lam})
        ],
    }
    print(
        f"Lambda={lam:.3f}: mean c4R "
        + " ".join(f"{x:+.5f}" for x in m)
        + f"  n={out[lam]['n']}  A={a:+.5f} B={b:+.2e}"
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
print(
    f"zero of B: Lambda* = {z}   (prediction: (1,1,0) 0.245, (2,1,0) 0.272, (1,1,1) 0.328)"
)
for rt in sorted({k[1] for k in means}):
    m = np.array([means[(lam, rt)]["m"] for lam in lams if (lam, rt) in means])
    ll = [lam for lam in lams if (lam, rt) in means]
    kk = np.where(np.diff(np.sign(m)))[0]
    zz = (
        ll[kk[0]]
        + (ll[kk[0] + 1] - ll[kk[0]]) * (-m[kk[0]]) / (m[kk[0] + 1] - m[kk[0]])
        if len(kk)
        else None
    )
    print(f"R~{rt}: zero of mean c4R at Lambda ~ {zz}")
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(
        json.dumps(
            {"fits": {str(k): v for k, v in out.items()}, "Lambda_star": z}, indent=1
        )
    )
