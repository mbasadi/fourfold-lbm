"""Schematic of the matching behind Proposition 3 (shape law) -> manuscript/figs/layer.pdf.

(a) One period of the fourfold pattern, theta from one axis to the next, with the interface straightened:
    the bulk Stokes flows of the two phases, their normal fluxes and slip at the circle r = R, and the
    displaced equimolar surface.
(b) A piece of the interface layer: the jumps of the outer stresses act on its faces, the integrated excess
    stresses T, Q and the moment M on its ends.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "manuscript" / "figs" / "layer.pdf"
mpl.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "savefig.pad_inches": 0.02})
RED, BLUE, GREY, GREEN = "#b2312c", "#1f5fa8", "0.35", "#2f7d3a"
LIQ, VAP, LAYER = "#e6eef7", "#ffffff", "#d9d9d9"


def arrow(ax, p, q, color="k", lw=0.9, ms=7, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def panel_a(ax):
    th = np.linspace(0, np.pi / 2, 400)
    x = th / (np.pi / 2)  # 0..1, axis to axis
    w = 0.13  # half-width of the layer (schematic)
    amp = 0.07  # exaggerated a4 R
    z = -amp * np.cos(4 * th)  # equimolar surface, drawn for m > 0 on the axes (a4 < 0)
    ax.fill_between(x, -0.75, z - w, color=LIQ, lw=0)
    ax.fill_between(x, z - w, z + w, color=LAYER, lw=0, alpha=0.8)
    ax.plot(x, z, color="k", lw=1.0)
    ax.plot(x, 0 * x, color="k", lw=0.7, ls="--")
    ax.text(1.02, 0.03, r"circle $r=R$", va="bottom", ha="left", fontsize=6.8)
    ax.text(1.02, -amp - 0.02, "equimolar surface", va="top", ha="left", fontsize=6.8)
    ax.plot([1.0, 1.0], [-amp - w, -amp + w], color="0.4", lw=0.6)
    # normal flux m cos(4 theta), both sides
    for t in (0.0, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 7 / 8, 1.0):
        c = np.cos(4 * t * np.pi / 2)
        if abs(c) < 0.1:
            continue
        zz = -amp * c
        L = 0.17 * c
        col = RED if c > 0 else BLUE
        for base in (zz - w - 0.2, zz + w + 0.03):
            arrow(ax, (t, base), (t, base + L if c > 0 else base - L * -1), color=col)
    # slip t sin(4 theta): opposite senses in the two phases
    for t in (1 / 8, 3 / 8, 5 / 8, 7 / 8):
        s = np.sin(4 * t * np.pi / 2)
        dx = 0.075 * s
        # mass leaves the liquid on the axes and enters on the diagonals: liquid moves toward the axes,
        # vapor away from them
        arrow(ax, (t + dx / 2, -0.47), (t - dx / 2, -0.47), color=GREEN)
        arrow(ax, (t - dx / 2, 0.42), (t + dx / 2, 0.42), color=GREEN)
    ax.text(0.02, 0.29, r"$m_v\cos4\theta$", color=RED, fontsize=7.5)
    ax.text(0.02, -0.42, r"$m_l\cos4\theta$", color=RED, fontsize=7.5)
    ax.text(0.125, 0.49, r"$t_v\sin4\theta$", color=GREEN, fontsize=7.5, ha="center")
    ax.text(0.125, -0.59, r"$t_l\sin4\theta$", color=GREEN, fontsize=7.5, ha="center")
    ax.text(0.5, 0.62, r"vapor ($\rho_v$): Stokes flow", ha="center", fontsize=7.5)
    ax.text(0.5, -0.7, r"liquid ($\rho_l$): Stokes flow", ha="center", fontsize=7.5)
    for t, lab in ((0, "axis"), (0.5, "diagonal"), (1, "axis")):
        ax.text(t, -0.86, lab, ha="center", fontsize=7, color=GREY)
        ax.text(t, -0.95, (r"$\theta=0$", r"$\pi/4$", r"$\pi/2$")[int(2 * t)], ha="center", fontsize=7, color=GREY)
    ax.set_xlim(-0.04, 1.3)
    ax.set_ylim(-1.0, 0.7)
    ax.axis("off")


def panel_b(ax):
    # element of the layer between two rays; the outer stresses act on its faces, the excesses on its ends
    x0, x1, y0, y1 = 0.25, 0.75, 0.40, 0.62
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=LAYER, ec="0.3", lw=0.7))
    yc = 0.5 * (y0 + y1)
    ax.plot([x0 - 0.05, x1 + 0.05], [yc, yc], color="k", lw=0.7, ls="--")
    ax.text(0.5, yc + 0.012, r"$r=R$", va="bottom", ha="center", fontsize=7)
    ax.text(0.5, y0 + 0.02, "layer", va="bottom", ha="center", fontsize=6.8, color="0.4")
    arrow(ax, (0.62, y1), (0.62, y1 + 0.14), color=BLUE)
    arrow(ax, (0.62, y0), (0.62, y0 - 0.14), color=BLUE)
    ax.text(0.64, y1 + 0.11, r"$\Sigma_{rr}$", color=BLUE, fontsize=7.5)
    arrow(ax, (0.33, y1 + 0.025), (0.5, y1 + 0.025), color=GREEN)
    arrow(ax, (0.5, y0 - 0.025), (0.33, y0 - 0.025), color=GREEN)
    ax.text(0.33, y1 + 0.05, r"$\Sigma_{r\theta}$", color=GREEN, fontsize=7.5, ha="left", va="bottom")
    ax.text(0.5, 0.12, "faces: jumps $\\mathcal{N}_4$, $\\mathcal{S}_4$ of the\nouter stresses; ends: excess\n"
            r"tension $\tilde T$, shear $\tilde Q$, moment $\tilde M$", ha="center", va="center", fontsize=6.8)
    arrow(ax, (x1, yc + 0.04), (x1 + 0.15, yc + 0.04), color="k", lw=1.1)
    arrow(ax, (x0, yc + 0.04), (x0 - 0.15, yc + 0.04), color="k", lw=1.1)
    ax.text(x1 + 0.08, yc + 0.06, r"$\tilde T$", ha="center", va="bottom", fontsize=8)
    arrow(ax, (x1 + 0.04, yc - 0.02), (x1 + 0.04, yc - 0.13), color="k", lw=0.8)
    ax.text(x1 + 0.06, yc - 0.1, r"$\tilde Q$", va="center", fontsize=8)
    ax.add_patch(FancyArrowPatch((x0 - 0.03, y1 - 0.02), (x0 - 0.03, y0 + 0.02), connectionstyle="arc3,rad=0.9",
                                 arrowstyle="-|>", mutation_scale=7, color=RED, lw=0.8))
    ax.text(x0 - 0.17, yc - 0.06, r"$\tilde M$", color=RED, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.0, 0.85)
    ax.axis("off")


def panel_c(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.0, 0.03), 1.0, 0.94, boxstyle="round,pad=0.0,rounding_size=0.03", fc="#f6f6f6",
                                ec="0.6", lw=0.5))
    lines = [
        (0.86, "outer flow (Stokes):", 7),
        (0.74, r"$4R\mathcal{N}_4-R\mathcal{S}_4=-30\,\nu\,(m_l+m_v)$", 8),
        (0.62, r"slip $t_l,t_v$ drops out", 6.8),
        (0.48, "layer (exact, symmetric stress):", 7),
        (0.36, r"$4R\mathcal{N}_4-R\mathcal{S}_4=60\,(\sigma a_4+Z_4/R)$", 8),
        (0.24, r"tension anisotropy $T_4$ drops out", 6.8),
        (0.1, r"$\Rightarrow\ a_4=-\nu(m_l+m_v)/2\sigma-Z_4/\sigma R$", 8),
    ]
    for y, t, fs in lines:
        ax.text(0.5, y, t, ha="center", va="center", fontsize=fs)


def main():
    fig = plt.figure(figsize=(7.0, 2.5))
    a = fig.add_axes([0.0, 0.02, 0.47, 0.9])
    b = fig.add_axes([0.485, 0.02, 0.25, 0.92])
    c = fig.add_axes([0.745, 0.08, 0.255, 0.84])
    panel_a(a)
    panel_b(b)
    panel_c(c)
    fig.text(0.005, 0.95, "(a)")
    fig.text(0.485, 0.95, "(b)")
    fig.text(0.745, 0.95, "(c)")
    fig.savefig(FIG, bbox_inches="tight")
    print("wrote", FIG)


if __name__ == "__main__":
    main()
