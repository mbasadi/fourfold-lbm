"""Convergence in 1/R (Sec. "The finite-size part") -> manuscript/figs/convergence.pdf. For each Lambda, R (a_eq - B), a_eq the equimolar surface (density moment), with B
fixed at its flat-interface prediction, against 1/R (G = -5.5, slow flow):
  symbols  node-held drops, R = 20-140 (symmetric_drops.json); bars: sampling errors; shaded: uncertainty of B
  line     fit of third degree in 1/R with B fixed (closed_summary.json)
  star     A_inf from flat interfaces and the inner problem alone (closed_summary.json)"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "closure"
sys.path.insert(0, str(ROOT / "scripts"))
from large_drop_figures import COLS, LAB, MARK, slow  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def main():
    S = {round(r["Lambda"], 4): r for r in json.load(open(D / "closed_summary.json"))}
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    xs = np.linspace(0, 0.052, 300)
    for ax, r in zip(axs, slow(-5.5)):
        lam = round(r["Lambda"], 4)
        c, R = COLS[lam], np.array(r["R"])
        y = np.array(r["aeqR"]) - r["B_flux_pred"] * R
        dB = r["dB_flux"] / np.maximum(xs, 1 / 145)
        fit = np.polyval(S[lam]["coef"][::-1], xs)
        ok = xs >= 1 / 145
        ax.fill_between(xs[ok], (fit - dB)[ok], (fit + dB)[ok], color=c, alpha=0.18, lw=0)
        ax.plot(xs, fit, color=c, lw=0.9)
        ax.errorbar(1 / R, y, np.array(r["Beq_se_pts"]) * R, fmt=MARK[lam], color=c, ms=4.2, mfc="white", mew=0.9, elinewidth=0.7, zorder=4)
        ax.plot(0, S[lam]["A_inf"], "*", color=c, ms=8, mec="k", mew=0.4, clip_on=False, zorder=6)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xlim(0, 0.052)
        ax.set_xticks([0, 0.02, 0.04])
        ax.set_xlabel(r"$1/R$")
        ax.set_title(LAB[lam], fontsize=8, pad=3)
        print(lam, y.round(4))
    axs[0].set_ylabel(r"$R\,(a_4^{\rm eq}-B_{\rm flux})$")
    axs[0].set_ylim(-0.022, 0.032)
    h = [Line2D([], [], color="0.3", marker="o", ls="", ms=4.2, mfc="white", mew=0.9), Line2D([], [], color="0.3", lw=0.9),
         Line2D([], [], color="0.6", marker="*", ls="", ms=8, mec="k", mew=0.4)]
    fig.legend(h, ["drops", r"third-degree fit, $B$ fixed", r"$A_\infty$ from flat interfaces and the inner problem"], loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=7,
               frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(ROOT / "manuscript" / "figs" / "convergence.pdf")


if __name__ == "__main__":
    main()
