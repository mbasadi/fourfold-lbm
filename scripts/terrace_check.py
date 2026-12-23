"""Parity argument and the terrace (R^-1/2) term.
(1) Parity: the first-order inner problem is linear in kappa and invariant under lattice inversion, so after the
computed differences (outer drives, each geometry's own family) any error of the 1/R theory is ODD between a drop and
a bubble in the reduced flux along the liquid->vapour normal. The measured residual is EVEN -> not a 1/R inner error.
(2) Terraces: near a lattice row direction (axis d = 1, diagonal d = 1/sqrt2) the local orientation of a circle changes
by d/R per step, so the flat-state (continuous-orientation) description fails for |theta - theta_sym| < ~ sqrt(d/R):
an even-in-kappa correction m4(R) - m4 = gamma S / sqrt(R), with
   S = q (8/pi) [ -Jhat(0+) + d_diag^(1/2) Jhat(pi/4-) ]   (zero flux in the breakdown regions; gamma = O(1), <= ~0.94)
Fit: residual(R) = c sqrt(R) + b/R per series (drop/bubble x liquid/vapour side); compare c (outward, bubbles sign-
flipped) with S. -> data/closure/terrace_check.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
sc = {round(x["Lambda"], 4): x for x in json.load(open(D / "side_compare.json"))}
out = []
for l in ("0.125", "0.1667", "0.25", "0.35"):
    rows = json.load(open(D / f"curved_{l}.json"))["rows"]; q = 2 * float(l)
    J0, J45 = rows[0]["Jhat"], rows[-1]["Jhat"]
    S = q * (8 / np.pi) * (-J0 + 0.7071**0.5 * J45)
    x = sc[round(float(l), 4)]; res = dict(Lambda=float(l), Jhat_axis=J0, Jhat_diag=J45, S=S, series={})
    for k in ("drop liquid", "drop vapour", "bubble liquid", "bubble vapour"):
        R = np.array(x[k]["R"]); y = np.array(x[k]["meas"]) - x[k]["pred"]
        A = np.c_[np.sqrt(R), 1 / R]; cb = np.linalg.lstsq(A, y, rcond=None)[0]
        c = cb[0] * (1 if k.startswith("drop") else -1)
        res["series"][k] = dict(c=c, b=cb[1], gamma=c / S, maxres=float(np.abs(A @ cb - y).max()))
    g = [v["gamma"] for v in res["series"].values()]
    res["gamma_mean"], res["gamma_sd"] = float(np.mean(g)), float(np.std(g))
    out.append(res)
    print(f"Lambda {l}: Jhat(axis) {J0:+.5f} Jhat(diag) {J45:+.5f} S {S * 1e4:+.1f}e-4 | gamma per series "
          f"{np.round(g, 2)} -> {np.mean(g):.2f} +- {np.std(g):.2f}")
gall = [v["gamma"] for r in out for v in r["series"].values()]
print(f"all 16 series: gamma = {np.mean(gall):.2f} +- {np.std(gall):.2f} (median {np.median(gall):.2f}); sign of c follows S at "
      f"{sum(1 for r in out for v in r['series'].values() if np.sign(v['c']) == np.sign(r['S']))}/16")
json.dump(out, open(D / "terrace_check.json", "w"), indent=1)
