"""Role of the second-order moment of the Guo source (Sec. "Origin of the resistance") -> manuscript/figs/source.pdf.
 (a) axis-normal interface with uniform flux: discrete pressure, viscous normal stress, and their sum
 (b) a4 of the equimolar surface against R with and without the moment, with the slopes predicted from flat interfaces
Data: data/closure/first_order_source.json (theory/first_order_source.py), symmetric_drops.json, closed_summary.json."""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from large_drop_figures import COLS, LAB, MARK, slow  # noqa: E402

d = json.load(open(ROOT / "data/closure/first_order_source.json"))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.28})
q = d["profile"]["guo"]
x, P, V = np.arange(19) - 9, np.array(q["P"]) * 1e5, np.array(q["visc"]) * 1e5
rho = np.array(q["rho"])
lo = -7.5
a.fill_between(x, lo, lo + (rho / rho.max()) * 2.2, color="0.88", lw=0)
a.plot(x, P, "o-", color=COLS[0.125], ms=3.4, lw=0.9, label=r"$P_n$")
a.plot(x, V, "s-", color=COLS[0.35], ms=3.2, lw=0.9, label=r"$2\Lambda\hat JF_n/\rho_n$")
a.plot(x, P + V, "-", color="k", lw=1.1, label="sum")
a.plot(x, np.array(d["profile"]["first"]["P"]) * 1e5, "--", color="0.45", lw=1.1, dashes=(4, 3), label=r"$P_n$, no moment")
a.set(xlim=(-8, 8), ylim=(-7.5, 8.5), xlabel=r"$n$ (lattice units)", ylabel=r"change of stress ($10^{-5}$)")
a.legend(fontsize=6.8, frameon=False, ncol=2, loc="upper left", handlelength=1.8, columnspacing=1.0)
a.set_title("(a)", loc="left", fontsize=8)
R = np.linspace(0, 95, 50)
for r in d["rows"]:
    lam = r["Lambda"]
    c = COLS[lam]
    b.plot(*(np.array(r["curve"])[1:].T * np.array([[1], [1e3]])), color=c, lw=0.9)
    b.plot(R, (r["pred"] * R + r["b"]) * 1e3, color=c, lw=0.7, ls="--")
    b.errorbar(r["R"], np.array(r["a4"]) * 1e3, np.array(r["a4_se"]) * 1e3, fmt=MARK[lam], color=c, ms=4.2, elinewidth=0.8, zorder=4)
    g = [f for f in slow(-5.5) if abs(f["Lambda"] - lam) < 1e-3][0]
    Rg = np.array(g["R"])
    b.plot(Rg[Rg < 100], (np.array(g["aeqR"]) / Rg)[Rg < 100] * 1e3, MARK[lam], color=c, ms=4.2, mfc="white", mew=0.9, zorder=5)
    b.plot(R, 0 * R + g["B_flux_pred"] * 1e3, ":", color=c, lw=0.8)
b.axhline(0, color="0.6", lw=0.5)
b.set(xlim=(0, 95), xlabel=r"$R$", ylabel=r"$a_4^{\rm eq}\ (10^{-3})$")
h = [Line2D([], [], color=COLS[k], marker=MARK[k], ls="", ms=4.2) for k in (0.125, 0.25, 0.35)] + [Line2D([], [], color="0.3", marker="o", ls="", ms=4.2, mfc="white", mew=0.9)]
b.legend(h, [LAB[k] for k in (0.125, 0.25, 0.35)] + ["Guo source"], fontsize=6.8, frameon=False, loc="upper left", handletextpad=0.2)
b.set_title("(b)", loc="left", fontsize=8)
fig.savefig(ROOT / "manuscript/figs/source.pdf")
