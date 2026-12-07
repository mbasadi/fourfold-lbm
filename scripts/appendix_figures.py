"""Appendix figures.

  manuscript/figs/kinetic_slab.pdf   (Appendix E) a through-flux slab of normal (2,1), Lambda = 1/4:
      density across the period with the two interfaces and the fan forces, and the change of density caused by the
      imposed flux, with the windows where the liquid plateaus are read. Data: data/closure/kinetic_slab_21.npz
      (theory/kinetic_slab_profile.py).
  manuscript/figs/inner_problem.pdf  (Appendix F) first-order outputs q K(theta) and Gamma(theta) for four Lambda
      (data/closure/curved2_<Lambda>.json) and the second-order Gamma_2(theta) at Lambda = 1/4 for drops and bubbles
      with three fit windows (data/closure/inner2_scan_final_0.25.json).
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D, FIGS = ROOT / "data" / "closure", ROOT / "manuscript" / "figs"
sys.path.insert(0, str(ROOT / "scripts"))
from large_drop_figures import COLS, LAB, MARK  # noqa: E402

mpl.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6,
                     "xtick.direction": "in", "ytick.direction": "in", "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})
RED, BLUE, GREY = "#b2312c", "#1f5fa8", "0.45"


def kinetic_slab():
    d = np.load(D / "kinetic_slab_21.npz")
    r, rs, phi = d["r"], d["r_s"], d["phi"]
    k, c1, c2, J = float(d["k"]), int(d["c1"]), int(d["c2"]), float(d["J"])
    n = r.size
    x = np.arange(n) / k  # physical distance along the normal
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True, gridspec_kw={"hspace": 0.08,
                                                                                   "height_ratios": [1, 1.15]})
    a.plot(x, r, color="k", lw=0.9)
    a.set_ylabel(r"$\rho$")
    a.set_ylim(-0.25, 2.75)
    for c, lab, col in ((c2 + 0.5, "condensing", BLUE), (c1 + 0.5, "evaporating", RED)):
        a.axvline(c / k, color=col, lw=0.6, ls=":")
        b.axvline(c / k, color=col, lw=0.6, ls=":")
        a.text(c / k, 2.55, lab, color=col, ha="center", va="bottom", fontsize=7)
    a.text(x[n // 2], 1.9, "liquid", ha="center", fontsize=7, color="0.3")
    a.text(8, 0.25, "vapor", ha="center", fontsize=7, color="0.3")
    a.text(x[-1] - 9, 0.25, "vapor", ha="center", fontsize=7, color="0.3")
    # imposed mean flux along +n
    for xx in (14, 48, 82):
        a.annotate("", xy=(xx + 7, 1.05), xytext=(xx, 1.05), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.25",
                                                                              mutation_scale=7))
    a.text(48 + 3.5, 1.15, r"$\hat J$", ha="center", va="bottom", fontsize=8)
    # fan forces (shape only)
    ax2 = a.twinx()
    ax2.fill_between(x, 0, -phi * np.sign(d["A"]) / np.abs(phi).max(), color="#c77c1e", alpha=0.3, lw=0)
    ax2.set_ylim(-1.2, 4.5)
    ax2.set_yticks([])
    a.text(x[n // 2] + 7, 0.45, r"fan $A\phi_l$", color="#c77c1e", fontsize=7, ha="left")
    a.text(1.5, 0.75, r"$-A\phi_v$", color="#c77c1e", fontsize=7, ha="left")
    a.text(0.01, 0.97, "(a)", transform=a.transAxes, va="top")

    dr = (r - rs) * 1e4
    b.plot(x, dr, color="k", lw=0.9)
    b.axhline(0, color="0.6", lw=0.5)
    w = (8.0, 12.0)
    for c, side, lab in ((c1, -1, r"$\rho_{l1}$"), (c2 + 1, +1, r"$\rho_{l2}$")):
        lo, hi = sorted(((c + side * w[0] * k) / k, (c + side * w[1] * k) / k))
        b.axvspan(lo, hi, color="0.88", lw=0)
        idx = (np.arange(int(w[0] * k), int(w[1] * k)) * side + c) % n
        v = dr[idx].mean()
        b.text(0.5 * (lo + hi), v + (0.35 if v > 0 else -0.35), lab, ha="center", va="bottom" if v > 0 else "top",
               fontsize=8)
    b.annotate("", xy=(x[n // 2] - 2, -1.88), xytext=(x[n // 2] - 2, 1.88),
               arrowprops=dict(arrowstyle="<->", lw=0.6, color=GREY, shrinkA=0, shrinkB=0, mutation_scale=6))
    b.text(x[n // 2] - 3, 0.5, r"$2\hat J/K$", ha="right", fontsize=7.5, color="0.25")
    b.set_ylabel(r"$10^4(\rho-\rho_{\rm static})$")
    b.set_xlabel("distance along the normal")
    b.set_ylim(-2.9, 2.9)
    b.set_xlim(0, x[-1])
    b.text(0.01, 0.97, "(b)", transform=b.transAxes, va="top")
    fig.savefig(FIGS / "kinetic_slab.pdf")
    plt.close(fig)
    print(f"slab: rho_l1 - rho_l2 = {(d['l1'] - d['l2']) * 1e4:+.2f}e-4, K = {2 * J / (d['l1'] - d['l2']):.3f}")


def inner_problem():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw={"wspace": 0.33})
    a, b, c = axs
    for lam in (0.125, 0.1667, 0.25, 0.35):
        rows = json.load(open(D / f"curved2_{lam}.json"))["rows"]
        th = np.degrees([r["theta"] for r in rows])
        q = 2 * lam
        a.plot(th, [q * r["K"] for r in rows], MARK[lam] + "-", color=COLS[lam], ms=3, mfc="white", mew=0.8, lw=0.8,
               label=LAB[lam])
        b.plot(th, [r["Gamma"] for r in rows], MARK[lam] + "-", color=COLS[lam], ms=3, mfc="white", mew=0.8, lw=0.8)
    a.set_ylabel(r"$qK(\theta)$")
    b.set_ylabel(r"$\Gamma(\theta)$")
    a.legend(fontsize=6.5, frameon=False, loc="lower left", handlelength=1.6, borderaxespad=0.2)
    S = json.load(open(D / "inner2_scan_final_0.25.json"))
    styles = {"a16": ("o", 16), "a20": ("s", 20), "a24": ("^", 24)}
    for kind, col in (("drop", BLUE), ("bubble", RED)):
        rows = S[kind]["rows"]
        deg = np.array([r["deg"] for r in rows])
        for key, (mk, _) in styles.items():
            g2 = np.array([r[key]["Gamma"] for r in rows])
            c.plot(deg, g2, mk, color=col, ms=3, mfc="white" if key != "a20" else col, mew=0.7, ls="none")
        g20 = np.array([r["a20"]["Gamma"] for r in rows])
        ok = deg >= 5
        c.plot(deg[ok], g20[ok], color=col, lw=0.7)
    c.axvspan(0, 5, color="0.88", lw=0)
    c.text(2.5, -1.9, "near-\naxis\nwedge", ha="center", va="top", fontsize=6.3, color="0.35")
    c.text(30, -2.4, "drops", color=BLUE, fontsize=7)
    c.text(30, -3.1, "bubbles", color=RED, fontsize=7)
    c.text(44, -7.9, r"fits from 16, 20, 24 l.u.", fontsize=6.3, ha="right", color="0.35")
    c.set_ylim(-8.4, 1.0)
    c.set_ylabel(r"$\Gamma_2(\theta)$, $\Lambda=1/4$")
    for ax, lab in zip(axs, "abc"):
        ax.set_xlim(0, 45)
        ax.set_xticks([0, 15, 30, 45])
        ax.set_xlabel(r"$\theta$ (degrees)")
        ax.axhline(0, color="0.7", lw=0.4) if ax is c else None
        ax.text(-0.2, 1.02, f"({lab})", transform=ax.transAxes, va="bottom")
    fig.savefig(FIGS / "inner_problem.pdf")
    plt.close(fig)


if __name__ == "__main__":
    kinetic_slab()
    inner_problem()
