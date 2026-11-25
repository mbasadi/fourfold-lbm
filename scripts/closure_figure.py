"""Paper figure: B from drops versus the flux prediction (theory/closure2.py), five 2D models."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parents[1] / "data" / "closure"
d = json.load(open(D / "closure_compare2.json"))
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
labels = {"G-5.5": "$G=-5.5$", "G-5.0": "$G=-5.0$", "G-5.8": "$G=-5.8$", "stencil6": "6th order", "stencil8": "8th order"}
for v, o in d.items():
    r = np.array(o["rows"])
    k = np.argsort(r[:, 0])
    s, b = np.polyfit(r[:, 1], r[:, 2], 1)
    (ln,) = ax[0].plot(r[k, 0], 1e3 * r[k, 2], "o", ms=3, label=labels[v])
    ax[0].plot(r[k, 0], 1e3 * r[k, 1], "--", color=ln.get_color(), lw=1)
    ax[1].plot(1e3 * r[:, 1], 1e3 * r[:, 2], "o", ms=3, color=ln.get_color())
    x = np.linspace(r[:, 1].min(), r[:, 1].max(), 10)
    ax[1].plot(1e3 * x, 1e3 * (s * x + b), "-", color=ln.get_color(), lw=0.8)
ax[0].set_xscale("log")
ax[0].set_xlabel(r"$\Lambda$")
ax[0].set_ylabel(r"$10^3B$")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].legend(fontsize=6, frameon=False)
lim = [-5, 8]
ax[1].plot(lim, lim, "k:", lw=0.8)
ax[1].set_xlabel(r"$10^3B_{\rm flux}$ (flat interfaces)")
ax[1].set_ylabel(r"$10^3B$ (drops)")
ax[0].text(0.02, 0.92, "(a)", transform=ax[0].transAxes)
ax[1].text(0.02, 0.92, "(b)", transform=ax[1].transAxes)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "manuscript" / "figs" / "closure.pdf"
fig.savefig(out)
print("wrote", out)
