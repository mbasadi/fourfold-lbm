"""Figures of the large drops (G = -5.5, R = 20-60, boxes 8R) from the committed summaries:

  manuscript/figs/flux_radius.pdf  - fourfold flux versus 1/R and the angular profile of its size-independent part
  manuscript/figs/large_drops.pdf  - a4 versus 1/R with the flat-interface intercept, and the shape identity

  manuscript/figs/large_models.pdf - a4 and flux versus 1/R at the other interaction strengths

Data: data/closure/bigbox2_corrected.json (per-radius a4 and Stokes-fit flux m = (m_l + m_v)/2, lattice-offset term
removed, averaged over four initial radii, with standard errors), data/closure/symmetric_drops.json (G = -5.8, -5.0), data/closure/flux_profile_<Lambda>.json (flux through a circle three lattice units inside the
interface at R = 40, 60, extrapolated pointwise, and the flat-interface prediction J(theta)),
data/closure/flux_profile_summary.json (fourfold amplitudes of those profiles).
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

# -Z4/sigma from the surface of tension of flat interfaces carrying the closure flux (Sec. "The displacement")
ZPRED = {0.125: -0.023, 0.1667: -0.031, 0.25: -0.041, 0.35: -0.049}

big = json.load(open(DATA / "bigbox2_corrected.json"))["rows"]
offset = {(t["Lambda"], t["Rt"]): t["pred_mean"] for t in json.load(open(DATA / "terrace_linear.json"))}
prof = {round(r["Lambda"], 4): r for r in json.load(open(DATA / "flux_profile_summary.json"))["rows"]}


def top_legend(fig, extra):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=COLS[k], marker=MARK[k], ls="", ms=4, mfc="white", mew=0.9) for k in COLS]
    lab = [LAB[k] for k in COLS]
    for ls, txt in extra:
        h.append(Line2D([], [], color="0.3", ls=ls, lw=0.9) if ls != "*" else
                 Line2D([], [], color="0.6", marker="*", ls="", ms=8, mec="k", mew=0.4))
        lab.append(txt)
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=len(h), fontsize=7, handletextpad=0.3,
               columnspacing=1.0)


def fits(x, y):
    """Linear and quadratic polynomials in x = 1/R through the four radii."""
    return np.polyfit(x, y, 1), np.polyfit(x, y, 2)


def panel_letter(ax, s):
    ax.text(-0.13, 1.02, s, transform=ax.transAxes, ha="left", va="bottom")


def flux_radius():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"wspace": 0.28, "width_ratios": [1.05, 1]})
    xs = np.linspace(0, 0.052, 100)
    a = ax[0]
    for d in big:
        lam = round(d["Lambda"], 4)
        c = COLS[lam]
        x = 1 / np.array(d["R"])
        m = np.array(d["m"]) * 1e4
        pl, pq = fits(x, m)
        a.plot(xs, np.polyval(pl, xs), color=c, lw=0.8)
        a.plot(xs, np.polyval(pq, xs), color=c, lw=0.8, ls="--")
        a.errorbar(x, m, np.array(d["m_se"]) * 1e4, fmt=MARK[lam], color=c, ms=4, mfc="white", mew=0.9, elinewidth=0.7)
        a.plot(0, d["m0_pred"] * 1e4, "*", color=c, ms=8, mec="k", mew=0.4, zorder=5, clip_on=False)
    a.axhline(0, color="0.6", lw=0.5)
    a.set_xlim(0, 0.052)
    a.set_xlabel(r"$1/R$")
    a.set_ylabel(r"fourfold flux $m$ ($10^{-4}$)")
    panel_letter(a, "(a)")

    a = ax[1]
    for lam in (0.125, 0.1667, 0.25, 0.35):
        D = json.load(open(DATA / f"flux_profile_{lam}.json"))
        t = np.degrees(np.array(D["theta"]))
        liq = np.array(D["m0"])[0] * 1e4
        pred = np.array(D["pred"]) * 1e4
        c = COLS[lam]
        a.plot(t, pred, color=c, lw=1.1)
        a.plot(t[::2], liq[::2], MARK[lam], color=c, ms=3, mfc="white", mew=0.7)
        sym = DATA / f"flux_profile_slow_{lam}.json"
        if sym.exists():  # drops held on a node (offsets sampled evenly), limit of slow flow
            a.plot(t[::3], np.array(json.load(open(sym))["m0"])[0][::3] * 1e4, MARK[lam], color=c, ms=3)
    a.axhline(0, color="0.6", lw=0.5)
    a.set_xlim(0, 45)
    a.set_xticks([0, 15, 30, 45])
    a.set_xlabel(r"$\theta$ (degrees)")
    a.set_ylabel(r"size-independent flux ($10^{-4}$)")
    a.text(1.0, -19.3, "axis", fontsize=7, color="0.3")
    a.text(44, -19.3, "diagonal", fontsize=7, color="0.3", ha="right")
    a.set_ylim(-20.5, 10)
    from matplotlib.lines import Line2D

    a.text(44, -13.5, "lines: flat interfaces\n" r"symbols: drops, $R\to\infty$", fontsize=6.5, ha="right", va="center")
    panel_letter(a, "(b)")
    top_legend(fig, [("-", "linear fit"), ("--", "quadratic fit"), ("*", "flat interfaces")])
    fig.savefig(FIGS / "flux_radius.pdf")
    plt.close(fig)


def large_drops():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"wspace": 0.28})
    xs = np.linspace(0, 0.052, 100)
    a, b = ax
    for d in big:
        lam = round(d["Lambda"], 4)
        c = COLS[lam]
        sig = d["sigma"]
        R = np.array(d["R"])
        x = 1 / R
        a4 = np.array(d["a4R"]) / R * 1e4
        pl, pq = fits(x, a4)
        a.plot(xs, np.polyval(pl, xs), color=c, lw=0.8)
        a.plot(xs, np.polyval(pq, xs), color=c, lw=0.8, ls="--")
        a.errorbar(x, a4, np.array(d["a4R_se"]) / R * 1e4, fmt=MARK[lam], color=c, ms=4, mfc="white", mew=0.9, elinewidth=0.7)
        a.plot(0, d["B_flux_pred"] * 1e4, "*", color=c, ms=8, mec="k", mew=0.4, zorder=5, clip_on=False)
        # shape identity of Proposition 3: a4 + nu m / sigma = -Z4/(sigma R) + ...
        s = a4 + NU * np.array(d["m"]) / sig * 1e4
        ql, qq = fits(x, s)
        b.plot(xs, np.polyval(ql, xs), color=c, lw=0.8)
        b.plot(xs, np.polyval(qq, xs), color=c, lw=0.8, ls="--")
        b.plot(x, s, MARK[lam], color=c, ms=4, mfc="white", mew=0.9)
        # layer part predicted from flat interfaces (Sec. displacement), no fit
        b.plot(xs, ZPRED[lam] * xs * 1e4, color=c, lw=0.7, ls=":")
    a.axhline(0, color="0.6", lw=0.5)
    a.set_xlim(0, 0.052)
    a.set_xlabel(r"$1/R$")
    a.set_ylabel(r"$a_4$ ($10^{-4}$)")
    panel_letter(a, "(a)")
    b.axhline(0, color="0.6", lw=0.5)
    b.set_xlim(0, 0.052)
    b.set_xlabel(r"$1/R$")
    b.set_ylabel(r"$a_4+\nu m/\sigma$ ($10^{-4}$)")
    b.text(0.05, -23.5, r"dotted: $-Z_4/\sigma R$ from flat interfaces", fontsize=6.5, ha="right")
    b.set_ylim(-25, 2)
    panel_letter(b, "(b)")
    top_legend(fig, [("-", "linear fit"), ("--", "quadratic fit"), ("*", r"$B_{\rm flux}$")])
    fig.savefig(FIGS / "large_drops.pdf")
    plt.close(fig)


def large_models(G):
    """a4 and flux of the node-centred drops at interaction strength G, slow limit (scripts/symmetric_drops.py)."""
    rows = [r for r in json.load(open(DATA / "symmetric_drops.json"))["fits"] if r["G"] == G and r["set"] == "slow"]
    pal = dict(zip([r["Lambda"] for r in rows], ["#2f7d3a", "#c77c1e", "#b2312c", "#6a3d9a"]))
    mk = dict(zip(pal, "s^Dv"))
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"wspace": 0.28})
    xs = np.linspace(0, 0.052, 100)
    for r in rows:
        c, x, R = pal[r["Lambda"]], 1 / np.array(r["R"]), np.array(r["R"])
        lab = {0.1667: r"$\Lambda=1/6$", 0.25: r"$\Lambda=1/4$"}.get(r["Lambda"], rf"$\Lambda={r['Lambda']:g}$")
        for a, y, star in ((ax[0], np.array(r["a4R"]) / R, r["B_flux_pred"]), (ax[1], np.array(r["m"]), r["m0_pred"])):
            pl, pq = fits(x, y * 1e4)
            a.plot(xs, np.polyval(pl, xs), color=c, lw=0.8)
            a.plot(xs, np.polyval(pq, xs), color=c, lw=0.8, ls="--")
            a.plot(x, y * 1e4, mk[r["Lambda"]], color=c, ms=4, mfc="white", mew=0.9, label=lab)
            a.plot(0, star * 1e4, "*", color=c, ms=8, mec="k", mew=0.4, zorder=5, clip_on=False)
    for a, yl, s in zip(ax, (r"$a_4$ ($10^{-4}$)", r"fourfold flux $m$ ($10^{-4}$)"), ("(a)", "(b)")):
        a.axhline(0, color="0.6", lw=0.5)
        a.set_xlim(0, 0.052)
        a.set_xlabel(r"$1/R$")
        a.set_ylabel(yl)
        panel_letter(a, s)
    from matplotlib.lines import Line2D

    h, lab = ax[0].get_legend_handles_labels()
    h += [Line2D([], [], color="0.3", lw=0.9), Line2D([], [], color="0.3", lw=0.9, ls="--"),
          Line2D([], [], color="0.6", marker="*", ls="", ms=8, mec="k", mew=0.4)]
    fig.legend(h, lab + ["linear fit", "quadratic fit", "flat interfaces"], loc="lower center", bbox_to_anchor=(0.5, 0.97),
               ncol=len(h), fontsize=7, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(FIGS / "large_models.pdf")
    plt.close(fig)


if __name__ == "__main__":
    flux_radius()
    large_drops()
    large_models(-5.8)
    print("wrote", FIGS / "flux_radius.pdf", FIGS / "large_drops.pdf")
