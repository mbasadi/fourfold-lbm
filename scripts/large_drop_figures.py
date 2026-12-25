"""Figures of the large drops, from the committed summaries:

  manuscript/figs/flux_radius.pdf  - G = -5.5: fourfold flux versus 1/R (node-held drops, slow flow, R = 20-140) and the
                                     angular profile of its size-independent part
  manuscript/figs/large_drops.pdf  - three interaction strengths: a4 versus 1/R with the flat-interface intercept, and
                                     the shape identity a_eq + nu m/sigma (a_eq: equimolar surface, density moment)

Data: data/closure/symmetric_drops.json (scripts/symmetric_drops.py; lattice-offset term removed, averages over four
initial radii, bars: sampling errors), data/closure/flux_profile_slow_<Lambda>.json (theory/flux_profile.py slow: flux through
a circle three lattice units inside the interface of node-held drops in slow flow, R = 60, 90, and 140 extrapolated pointwise, and
the flat-interface prediction J(theta)),
data/closure/closed_summary.json (layer part Z4 from flat interfaces).
"""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA, FIGS = ROOT / "data" / "closure", ROOT / "manuscript" / "figs"
mpl.rcParams.update(
    {
        "font.size": 8,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.0,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)
W2 = 7.0
NU = 1 / 6  # tau+ = 1
COLS = {0.125: "#1f5fa8", 0.1667: "#2f7d3a", 0.25: "#c77c1e", 0.35: "#b2312c"}
MARK = {0.125: "o", 0.1667: "s", 0.25: "^", 0.35: "D"}
LAB = {0.125: r"$\Lambda=1/8$", 0.1667: r"$\Lambda=1/6$", 0.25: r"$\Lambda=1/4$", 0.35: r"$\Lambda=0.35$"}

COLS[0.5], MARK[0.5], LAB[0.5] = "#6a3d9a", "v", r"$\Lambda=0.5$"
XS = np.linspace(0, 0.052, 100)


def slow(G):
    """Fits of the node-held drops at interaction strength G in the limit of slow flow."""
    return [r for r in json.load(open(DATA / "symmetric_drops.json"))["fits"] if r["G"] == G and r["set"] == "slow"]


def draw(a, r, y, e, star=None):
    """Points with errors, third-degree fit in 1/R to all radii, first-degree fit to R <= 60."""
    lam, x = round(r["Lambda"], 4), 1 / np.array(r["R"])
    c = COLS[lam]
    a.plot(XS, np.polyval(np.polyfit(x[:4], y[:4], 1), XS), color=c, lw=0.7, ls="--")
    a.plot(XS, np.polyval(np.polyfit(x, y, 3), XS), color=c, lw=0.9)
    a.errorbar(x, y, e, fmt=MARK[lam], color=c, ms=3.8, mfc="white", mew=0.9, elinewidth=0.7)
    if star is not None:
        a.plot(0, star, "*", color=c, ms=8, mec="k", mew=0.4, zorder=5, clip_on=False)


def top_legend(fig, extra, lams=(0.125, 0.1667, 0.25, 0.35)):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=COLS[k], marker=MARK[k], ls="", ms=4, mfc="white", mew=0.9) for k in lams]
    lab = [LAB[k] for k in lams]
    for ls, txt in extra:
        h.append(Line2D([], [], color="0.3", ls=ls, lw=0.9) if ls != "*" else
                 Line2D([], [], color="0.6", marker="*", ls="", ms=8, mec="k", mew=0.4))
        lab.append(txt)
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=len(h), fontsize=7, handletextpad=0.3,
               columnspacing=1.0)


def panel_letter(ax, s):
    ax.text(-0.13, 1.02, s, transform=ax.transAxes, ha="left", va="bottom")


def flux_radius():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"wspace": 0.28, "width_ratios": [1.05, 1]})
    a = ax[0]
    for r in slow(-5.5):
        draw(a, r, np.array(r["m"]) * 1e4, np.array(r["m0_se_pts"]) * 1e4, r["m0_pred"] * 1e4)
    a.axhline(0, color="0.6", lw=0.5)
    a.set_xlim(0, 0.052)
    a.set_xlabel(r"$1/R$")
    a.set_ylabel(r"fourfold flux $m$ ($10^{-4}$)")
    panel_letter(a, "(a)")

    a = ax[1]
    for lam in (0.125, 0.1667, 0.25, 0.35):
        D = json.load(open(DATA / f"flux_profile_slow_{lam}.json"))
        t = np.degrees(np.array(D["theta"]))
        liq = np.array(D["m0"])[0] * 1e4
        pred = np.array(D["pred"]) * 1e4
        c = COLS[lam]
        a.plot(t, pred, color=c, lw=1.1)
        a.plot(t[::2], liq[::2], MARK[lam], color=c, ms=3, mfc="white", mew=0.7)
    a.axhline(0, color="0.6", lw=0.5)
    a.set_xlim(0, 45)
    a.set_xticks([0, 15, 30, 45])
    a.set_xlabel(r"$\theta$ (degrees)")
    a.set_ylabel(r"size-independent flux ($10^{-4}$)")
    a.text(1.0, -10.6, "axis", fontsize=7, color="0.3")
    a.text(44, -10.6, "diagonal", fontsize=7, color="0.3", ha="right")
    a.set_ylim(-11.2, 10)
    from matplotlib.lines import Line2D

    a.text(44, -7.2, "lines: flat interfaces\n" r"symbols: drops, $R\to\infty$", fontsize=6.5, ha="right", va="center")
    panel_letter(a, "(b)")
    top_legend(fig, [("-", "third degree"), ("--", r"first degree, $R\leq60$"), ("*", "flat interfaces")])
    fig.savefig(FIGS / "flux_radius.pdf")
    plt.close(fig)


def large_drops():
    fig, ax = plt.subplots(2, 3, figsize=(W2, 4.0), sharex=True, gridspec_kw={"wspace": 0.24, "hspace": 0.08})
    for j, G in enumerate((-5.0, -5.5, -5.8)):
        for r in slow(G):
            R, lam = np.array(r["R"]), r["Lambda"]
            a4 = np.array(r["a4R"]) / R * 1e4
            draw(ax[0, j], r, a4, np.array(r["B_se_pts"]) * 1e4, r["B_flux_pred"] * 1e4)
            draw(ax[1, j], r, np.array(r["aeqR"]) / R * 1e4 + NU * np.array(r["m"]) / r["sigma"] * 1e4, np.array(r["res_se_pts"]) * 1e4)
            if G == -5.5:  # layer part predicted from flat interfaces, no fit
                s = [x for x in json.load(open(DATA / "closed_summary.json")) if x["Lambda"] == lam][0]
                ax[1, j].plot(XS, s["A_layer"] * XS * 1e4, color=COLS[round(lam, 4)], lw=0.8, ls=":")
        ax[0, j].set_title(rf"$G={G:.1f}$", fontsize=8, pad=3)
        ax[1, j].set_xlabel(r"$1/R$")
        ax[1, j].plot(0, 0, "*", color="0.6", ms=8, mec="k", mew=0.4, zorder=6, clip_on=False)
        for i in (0, 1):
            ax[i, j].axhline(0, color="0.6", lw=0.5)
            ax[i, j].set_xlim(0, 0.052)
            ax[i, j].text(0.96, 0.05 if i == 0 else 0.93, f"({'abcdef'[3 * i + j]})", transform=ax[i, j].transAxes, ha="right", va="bottom" if i == 0 else "top")
    ax[0, 0].set_ylabel(r"$a_4$ ($10^{-4}$)")
    ax[1, 0].set_ylabel(r"$a_4^{\rm eq}+\nu m/\sigma$ ($10^{-4}$)")
    top_legend(fig, [("-", "third degree"), ("--", r"first degree, $R\leq60$"), ("*", "prediction")], (0.125, 0.1667, 0.25, 0.35, 0.5))
    fig.savefig(FIGS / "large_drops.pdf")
    plt.close(fig)


if __name__ == "__main__":
    flux_radius()
    large_drops()
    print("wrote", FIGS / "flux_radius.pdf", FIGS / "large_drops.pdf")
