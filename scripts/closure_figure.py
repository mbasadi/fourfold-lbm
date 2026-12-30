"""Paper figure: B from small drops (open) and large drops (filled, symmetric_drops.json) versus the flux prediction (theory/closure2.py), five 2D models."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parents[1] / "data" / "closure"
d = json.load(open(D / "closure_compare2.json"))  # rows: Lambda, B_flux (replaced below), B of the small drops
Q = json.load(open(D / "closure2_quadrature.json"))  # spline projection, virial tension
for v in d:
    pred = lambda lam: [q["B"]["spline"] for q in Q[v] if abs(q["Lambda"] - lam) < 1e-3]  # noqa: E731
    d[v]["rows"] = [[x[0], pred(x[0])[0]] + list(x[2:]) for x in d[v]["rows"] if pred(x[0])]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_drop_figures  # noqa: E402, F401  (sets the style)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
labels = {"G-5.5": "$G=-5.5$", "G-5.0": "$G=-5.0$", "G-5.8": "$G=-5.8$", "stencil6": "6th order", "stencil8": "8th order"}
S = [r for r in json.load(open(D / "symmetric_drops.json"))["fits"] if r["set"] == "slow" and "B_cub" in r]
for v, o in d.items():
    r = np.array(o["rows"])
    k = np.argsort(r[:, 0])
    s, b = np.polyfit(r[:, 1], r[:, 2], 1)
    res = r[:, 2] - (s * r[:, 1] + b)
    print(f"{v}: slope {s:.3f} intercept {b * 1e3:+.3f}e-3 rms {res.std() * 1e4:.2f}e-4  n {len(r)}")
    (ln,) = ax[0].plot(r[k, 0], 1e3 * r[k, 2], "o", ms=3, mfc="white", mew=0.8, label=labels[v])
    ax[0].plot(r[k, 0], 1e3 * r[k, 1], "--", color=ln.get_color(), lw=1)
    ax[1].plot(1e3 * r[:, 1], 1e3 * r[:, 2], "o", ms=3, mfc="white", mew=0.8, color=ln.get_color())
    for t in S:  # asymptotic values: large drops, slow flow, third degree in 1/R
        if f"G{t['G']}" == v:
            for a, x in ((ax[0], t["Lambda"]), (ax[1], 1e3 * t["B_flux_pred"])):
                a.errorbar(x, 1e3 * t["B_cub"], 1e3 * t["B_tot"], fmt="D", ms=3.2, color=ln.get_color(), mec="k", mew=0.4, elinewidth=0.7, zorder=5)
    x = np.linspace(r[:, 1].min(), r[:, 1].max(), 10)
    ax[1].plot(1e3 * x, 1e3 * (s * x + b), "-", color=ln.get_color(), lw=0.8)
ax[0].set_xscale("log")
ax[0].set_xlabel(r"$\Lambda$")
ax[0].set_ylabel(r"$10^3B_{\rm fit}$, $10^3B$")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].legend(fontsize=6, frameon=False)
lim = [-5, 8]
ax[1].plot(lim, lim, "k:", lw=0.8)
ax[1].set_xlabel(r"$10^3B_{\rm flux}$ (flat interfaces)")
ax[1].set_ylabel(r"$10^3B_{\rm fit}$, $10^3B$ (drops)")
ax[0].text(0.02, 0.92, "(a)", transform=ax[0].transAxes)
ax[1].text(0.02, 0.92, "(b)", transform=ax[1].transAxes)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "manuscript" / "figs" / "closure.pdf"
fig.savefig(out)
print("wrote", out)
