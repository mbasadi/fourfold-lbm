"""Window study for the bubbles' exterior (liquid) and interior (vapour) fluxes, from the cached ring profiles
($FOURFOLD_WORK/prof/bub_*.npz). For each window, the k-averaged R(m + m4) per R, the terrace-corrected residual against the inner
prediction (as scripts/side_compare.py), and fits a + b/R. Bubbles still moving (centre off both symmetric points by
> 0.02) can be excluded. Also the drops' liquid side for comparison. -> data/closure/bubble_windows.json"""
import os

import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "theory"))
from interface_stress import BASIS, fit_phase  # noqa: E402
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles
NU, CL2 = 1 / 6, 0.16012
D = ROOT / "data/closure"
sc = {round(x["Lambda"], 4): x for x in json.load(open(D / "side_compare.json"))}
ba = {round(x["Lambda"], 4): x for x in json.load(open(D / "bubbles_aws.json"))}
Tb = json.load(open(D / "terrace_linear_bubbles.json")); Pb = json.load(open(D / "per_offset_bubbles.json"))
def moving(lam, Rt, k):
    x = [p for p in Pb if p["Lambda"] == lam and p["Rt"] == Rt and p["k"] == k][0]
    node = abs(x["cx"]) < .02 and abs(x["cy"]) < .02; plaq = abs(abs(x["cx"]) - .5) < .02 and abs(abs(x["cy"]) - .5) < .02
    return not (node or plaq)
def flux(t, R, side, d0, d1):
    r, rho, jr4, ut4 = t[:, 0], t[:, 1], t[:, 4], t[:, 5]
    if side == "out": sel, pw = (r >= R + d0) & (r <= R + d1), (-4, -2)
    else: sel, pw = (r >= d0) & (r <= R - d1), (4, 6)
    c, rel = fit_phase(r[sel], jr4[sel] / rho[sel], ut4[sel], pw); rb = rho[sel].mean()
    return rb * sum(ci * BASIS[k][0](R, rb * NU) for ci, k in zip(c, pw))
out = []
wins = {"out": [(5, 14), (7, 20), (10, 25), (5, 25), (12, 28)], "in": [(4, 5), (4, 8), (2, 10)]}
for lam, lamf in (("0.125", 0.125), ("0.1667", 0.1667), ("0.25", 0.25), ("0.35", 0.35)):
    L4 = round(lamf, 4); x = sc[L4]; m4 = None
    tb = [t for t in Tb if abs(t["Lambda"] - lamf) < 1e-3]
    for side, key in (("out", "bubble liquid"), ("in", "bubble vapour")):
        pred = x[key]["pred"]; meas0 = np.array(x[key]["meas"]); Rs = np.array(x[key]["R"])
        for excl in (False, True):
            for (d0, d1) in wins[side]:
                res = []
                for i, Rt in enumerate((20, 30, 40, 60)):
                    ks = [k for k in range(4) if not (excl and moving(lamf, Rt, k))]
                    vals, Rv, base, pm = [], [], [], []
                    for k in ks:
                        z = np.load(f"{WORK}/prof/bub_{lam}_{Rt}_{k}.npz"); R = float(z["R"])
                        vals.append(flux(z["t"], R, side, d0, d1)); base.append(flux(z["t"], R, side, *wins[side][0])); Rv.append(R)
                        pm.append(tb[i]["pred"][k])
                    # residual = default residual + R * (mean flux change from the window and from the subset) - terrace correction of the subset
                    allbase = np.mean([flux(np.load(f"{WORK}/prof/bub_{lam}_{Rt}_{k}.npz")["t"], float(np.load(f"{WORK}/prof/bub_{lam}_{Rt}_{k}.npz")["R"]), side, *wins[side][0]) for k in range(4)])
                    d = np.mean(vals) - allbase
                    res.append(meas0[i] - pred + Rs[i] * d - Rs[i] * np.mean(pm))
                res = np.array(res); A = np.c_[np.ones(4), 1 / Rs]; ab, *_ = np.linalg.lstsq(A, res, rcond=None)
                o = dict(Lambda=L4, side=side, window=[d0, d1], exclude_moving=excl, resid=res.tolist(), a=ab[0], b=ab[1], rms=float(np.std(A @ ab - res)))
                out.append(o)
                print(f"Lambda {lam} {side:3s} window {d0:>2}-{d1:<2} {'excl. moving' if excl else 'all         '}: resid {np.round(res, 4)} -> a {ab[0]:+.4f} b {ab[1]:+.3f} (rms {o['rms']:.1e})", flush=True)
json.dump(out, open(D / "bubble_windows.json", "w"), indent=1)
