"""Two lattice sketches.

  manuscript/figs/flat_links.pdf   - why only an axis-normal flat interface can be at rest (rest states):
                                     D2Q9 links and the lattice lines n = N.x for N = (1,0), (1,1), (2,1)
  manuscript/figs/curved_step.pdf  - a link step from a point near a curved interface (Eq. curvop): the distance from
                                     the circle changes by j c + j^2 kappa (t.e)^2 / 2 and the normal turns by
                                     j kappa (t.e)

The geometry is computed, not drawn by hand: the shifts s_i = e_i.N, the step and its decomposition are exact.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "manuscript" / "figs"
mpl.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})
RED, BLUE, GREEN, GREY = "#b2312c", "#1f5fa8", "#2f7d3a", "0.55"
D2Q9 = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
W = {1: 1 / 9, 2: 1 / 36}


def arrow(ax, p, q, color="k", lw=0.9, ms=7, style="-|>", z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=z))


def flat_links():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.65), gridspec_kw={"wspace": 0.05})
    cmap = plt.get_cmap("Blues")
    for ax, N, title in zip(axs, [(1, 0), (1, 1), (2, 1)], ["(a)  $\\mathbf{N}=(1,0)$", "(b)  $\\mathbf{N}=(1,1)$",
                                                             "(c)  $\\mathbf{N}=(2,1)$"]):
        N = np.array(N)
        h = 3
        xs = np.arange(-h, h + 1)
        X, Y = np.meshgrid(xs, xs)
        n = N[0] * X + N[1] * Y
        # an interface profile across the lines, liquid at negative n
        nn = np.linspace(-12, 12, 400)
        prof = lambda v: 0.5 * (1 - np.tanh(v / (1.6 * np.linalg.norm(N))))  # noqa: E731
        # lattice lines n = const, shaded by the density
        for k in range(n.min() - 1, n.max() + 2):
            # line N.x = k inside the box
            if N[1] == 0:
                pts = np.array([[k / N[0], -h - 0.45], [k / N[0], h + 0.45]])
            else:
                xx = np.linspace(-h - 0.45, h + 0.45, 50)
                yy = (k - N[0] * xx) / N[1]
                m = np.abs(yy) <= h + 0.45
                if m.sum() < 2:
                    continue
                pts = np.c_[xx[m], yy[m]]
            ax.plot(pts[:, 0], pts[:, 1], color=cmap(0.15 + 0.75 * prof(k)), lw=2.4, solid_capstyle="butt", zorder=1)
        ax.scatter(X, Y, s=5, color="0.3", zorder=2)
        # links from the centre node, labelled by the shift s = e.N
        for e in D2Q9:
            e = np.array(e)
            s = int(e @ N)
            col = {0: GREY}.get(abs(s), [BLUE, GREEN, RED][min(abs(s), 3) - 1])
            arrow(ax, (0, 0), tuple(e * 0.97), color=col, lw=1.0, ms=6)
            lab = f"{s:+d}" if s else "0"
            ax.text(*(e * 1.32), lab, ha="center", va="center", fontsize=7, color=col, zorder=4,
                    bbox=dict(fc="white", ec="none", pad=0.15, alpha=0.85))
        arrow(ax, (-h + 0.2, h - 0.35), tuple(np.array([-h + 0.2, h - 0.35]) + 1.1 * N / np.linalg.norm(N)),
              color="k", lw=1.0, ms=7)
        ax.text(-h + 0.25, h - 0.05, r"$\mathbf{n}$", fontsize=8, ha="left", va="bottom", zorder=5, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
        ax.set_xlim(-h - 0.5, h + 0.5)
        ax.set_ylim(-h - 0.5, h + 0.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=8, loc="left", pad=2)
        shifts = sorted({int(np.array(e) @ N) for e in D2Q9})
        ax.text(0, -h - 0.75, "shifts $s_i$: " + ", ".join(f"{s:+d}" if s else "0" for s in shifts),
                ha="center", va="top", fontsize=7)
    axs[0].text(0, -h - 1.35, "a rest interface exists", ha="center", va="top", fontsize=7)
    for ax in axs[1:]:
        ax.text(0, -h - 1.35, "no rest interface", ha="center", va="top", fontsize=7)
    fig.savefig(FIGS / "flat_links.pdf")
    plt.close(fig)


def curved_step():
    # P on a node at the top of a circle of radius R (normal along y); a diagonal step of j links
    R, phi, j = 4.0, 0.45, 2
    e = np.array([1.0, 1.0])
    P = np.array([0.0, 0.0])
    C = np.array([0.0, -R - phi])
    nP, tP = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    Q = P + j * e
    kap = 1 / R
    c, te = e @ nP, e @ tP
    rQ = np.linalg.norm(Q - C)
    nQ = (Q - C) / rQ
    print(f"curved step: exact phi' {rQ - R:.4f}, first order {phi + j * c + 0.5 * j**2 * kap * te**2:.4f}; "
          f"turn {np.degrees(np.arccos(nQ @ nP)):.1f} deg, first order {np.degrees(j * kap * te):.1f} deg")

    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    GX, GY = np.meshgrid(np.arange(-2, 5), np.arange(-1, 4))
    ax.scatter(GX, GY, s=4, color="0.65", zorder=1)

    def arc(r, **kw):
        a = np.linspace(np.radians(55), np.radians(118), 200)
        ax.plot(C[0] + r * np.cos(a), C[1] + r * np.sin(a), **kw)

    arc(R, color="k", lw=0.9, ls="--")
    arc(R + phi + j * c, color=BLUE, lw=0.7, ls=":")
    # flat levels: straight lines parallel to the tangent at P
    xs = np.array([-2.3, 4.0])
    ax.plot(xs, [0, 0], color=BLUE, lw=0.7)
    ax.plot(xs, [j * c, j * c], color=BLUE, lw=0.7, ls="-.")
    ax.text(-2.3, 0.08, r"flat: $\varphi$", color=BLUE, fontsize=7, va="bottom")
    ax.text(-2.3, j * c + 0.08, r"flat: $\varphi+jc$", color=BLUE, fontsize=7, va="bottom")
    ax.text(-1.15, C[1] + R * np.sin(np.radians(105)) - 0.3, r"$r=R$", fontsize=7, ha="right", va="top")
    # the step
    arrow(ax, tuple(P), tuple(Q), color="k", lw=1.2, ms=8, z=5)
    ax.text(*(0.5 * (P + Q) + np.array([-0.12, 0.08])), r"$j\,\mathbf{e}$", ha="right", va="bottom", fontsize=8)
    ax.scatter(*P, s=14, color="k", zorder=6)
    ax.scatter(*Q, s=14, color="k", zorder=6)
    ax.text(*(P + np.array([-0.12, 0.1])), "$P$", ha="right", va="bottom")
    ax.text(*(Q + np.array([-0.15, 0.12])), "$P'$", ha="right", va="bottom")
    # distances from the circle
    footP, footQ = C + R * nP, C + R * nQ
    for a_, b_, lab, dx in ((P, footP, r"$\varphi$", 0.1), (Q, footQ, r"$\varphi'$", 0.12)):
        ax.annotate("", xy=tuple(a_), xytext=tuple(b_), arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.25",
                                                                         shrinkA=0, shrinkB=0, mutation_scale=6))
    ax.text(0.1, -phi / 2, r"$\varphi$", fontsize=8, va="center", ha="left")
    mid = 0.5 * (Q + footQ)
    ax.text(mid[0] + 0.12, mid[1] - 0.25, r"$\varphi'$", fontsize=8, ha="left", va="center")
    # curvature term: between the arc at distance phi + j c and P'
    gq = C + (R + phi + j * c) * nQ
    ax.annotate("", xy=tuple(Q), xytext=tuple(gq), arrowprops=dict(arrowstyle="-", lw=3.0, color=GREEN,
                                                                   shrinkA=0, shrinkB=0))
    ax.text(Q[0] + 0.22, Q[1] - 0.28, r"$\frac{1}{2}j^2\kappa(\mathbf{t}\cdot\mathbf{e})^2$", color=GREEN, fontsize=7.5,
            ha="left", va="center")
    # normals
    arrow(ax, tuple(P), tuple(P + 0.9 * nP), color=RED, lw=0.9)
    ax.text(*(P + np.array([0.08, 0.75])), r"$\mathbf{n}$", color=RED, ha="left", va="center")
    arrow(ax, tuple(Q), tuple(Q + 0.9 * nQ), color=RED, lw=0.9)
    ax.plot(*np.c_[Q, Q + 0.9 * nP], color=RED, lw=0.5)
    ax.text(*(Q + 0.95 * nQ + np.array([0.08, 0.0])), r"$\mathbf{n}'$", color=RED, ha="left", va="bottom")
    ax.text(Q[0] + 0.55, Q[1] + 0.55, r"turned by $j\kappa(\mathbf{t}\cdot\mathbf{e})$", color=RED, fontsize=7,
            ha="left", va="center")
    ax.set_xlim(-2.4, 5.6)
    ax.set_ylim(-1.2, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(FIGS / "curved_step.pdf")
    plt.close(fig)


if __name__ == "__main__":
    flat_links()
    curved_step()
