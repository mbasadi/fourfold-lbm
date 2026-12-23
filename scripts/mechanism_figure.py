"""Overview figure: measured shape of a D3Q19 drop and the steady evaporation-condensation cycle of a
D2Q9 drop, with the chain of the mechanism.

  extract:  python scripts/mechanism_figure.py extract d3.bin 64 d2.bin 96
            (fields from solver/sc3d and solver/sc2d at TRT Lambda = 0.5, tau+ = 1, G = -5.5;
             writes data/mechanism/fields.npz, small enough to commit)
  plot:     python scripts/mechanism_figure.py            -> manuscript/figs/mechanism.pdf

Runs used for the paper:
  TRT_LAMBDA=0.5 sc3d 64 64 13.3 32 32 32 40000 d3.bin
  TRT_LAMBDA=0.5 sc2d 96 20.3 48 48 80000 d2.bin
"""

import math
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
OUT = ROOT / "data" / "mechanism" / "fields.npz"
FIG = ROOT / "manuscript" / "figs" / "mechanism.pdf"


def extract(d3, L3, d2, L2):
    import an
    import an3d
    import isotropy as iso
    from scipy.ndimage import spline_filter

    # --- sphere: radius along a (polar, azimuth) grid of rays
    rho3 = an3d.load(d3, L3)[0]
    o3 = an3d.measure(rho3)
    excess = np.clip(rho3 - o3["level"], 0, None)
    c3 = iso.periodic_centroid(excess)
    th = np.linspace(0, math.pi, 91)
    ph = np.linspace(0, 2 * math.pi, 181)
    T, P = np.meshgrid(th, ph, indexing="ij")
    # array axes are (z, y, x); direction components must follow the same order
    nz, ny, nx = np.cos(T), np.sin(T) * np.sin(P), np.sin(T) * np.cos(P)
    dirs = np.stack((nz.ravel(), ny.ravel(), nx.ravel()), axis=1)
    coef = spline_filter(rho3, order=3, mode="grid-wrap")
    rad = iso.ray_radii(coef, c3, dirs, o3["level"], o3["Req"], True).reshape(T.shape)
    # remove the mean and the translation (l = 1) with area weights
    w = np.sin(T).ravel()
    design = np.column_stack((np.ones(w.size), dirs))
    sol = np.linalg.lstsq(design * w[:, None] ** 0.5, rad.ravel() * w**0.5, rcond=None)[0]
    delta3 = ((rad.ravel() - design[:, 1:] @ sol[1:]) / sol[0] - 1.0).reshape(T.shape)

    # --- circle: density and velocity
    a2 = an.load(d2, L2)
    o2 = an.measure(a2[0])
    np.savez_compressed(
        OUT,
        theta=th,
        phi=ph,
        delta3=delta3,
        c4=o3["c4"],
        R3=o3["Req"],
        rho2=a2[0].astype(np.float32),
        ux2=a2[1].astype(np.float32),
        uy2=a2[2].astype(np.float32),
        level2=o2["level"],
        centre2=np.array(o2["centre"]),
        a4=o2["a4"],
        R2=o2["Req"],
    )
    print(f"sphere c4R={o3['c4'] * o3['Req']:+.4f} R={o3['Req']:.2f}; circle a4R={o2['a4'] * o2['Req']:+.4f} R={o2['Req']:.2f}")


def plot():
    d = np.load(OUT)
    mpl.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.linewidth": 0.6,
            "savefig.pad_inches": 0.02,
        }
    )
    RED, BLUE = "#b2312c", "#1f5fa8"
    fig = plt.figure(figsize=(7.0, 2.75))

    # ---------------------------------------------------------------- (a) sphere
    ax = fig.add_axes([-0.03, 0.0, 0.36, 1.0], projection="3d")
    T, P = np.meshgrid(d["theta"], d["phi"], indexing="ij")
    delta = d["delta3"]
    amp = np.abs(delta).max()
    ex = 0.22 / amp  # exaggeration: largest deviation drawn as 22% of the radius
    r = 1 + ex * delta
    X, Y, Z = r * np.sin(T) * np.cos(P), r * np.sin(T) * np.sin(P), r * np.cos(T)
    norm = TwoSlopeNorm(vcenter=0, vmin=-amp, vmax=amp)
    cmap = plt.get_cmap("RdBu_r")
    # simple diffuse shading from the surface normal, so the relief reads in print
    tu = np.stack([np.gradient(c, axis=0) for c in (X, Y, Z)], -1)
    tv = np.stack([np.gradient(c, axis=1) for c in (X, Y, Z)], -1)
    nrm = np.cross(tu, tv)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
    nrm *= np.sign(np.sum(nrm * np.stack((X, Y, Z), -1), axis=-1, keepdims=True))
    light = np.array([0.55, 0.35, 0.75]); light /= np.linalg.norm(light)
    lum = 0.72 + 0.28 * np.clip(nrm @ light, 0, 1)
    col = cmap(norm(delta))
    col[..., :3] *= lum[..., None]
    ax.plot_surface(X, Y, Z, facecolors=col, rstride=1, cstride=1, linewidth=0,
                    antialiased=False, shade=False, rasterized=True)
    for v, lab in (((1, 0, 0), "$x$"), ((0, 1, 0), "$y$"), ((0, 0, 1), "$z$")):
        v = np.array(v, float)
        ax.plot(*np.c_[v * 1.25, v * 1.6], color="k", lw=0.8)
        ax.text(*(v * 1.75), lab, ha="center", va="center")
    ax.view_init(elev=24, azim=35)
    ax.set_box_aspect((1, 1, 1))
    lim = 1.15
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_axis_off()
    fig.text(0.01, 0.94, "(a)")
    c4R = float(d["c4"] * d["R3"])
    fig.text(0.155, 0.06, rf"D3Q19, $R={float(d['R3']):.0f}$, $\Lambda=1/2$" "\n"
             rf"$c_4R={c4R:.3f}$, deviation $\times{ex:.0f}$", ha="center", fontsize=7)
    cax = fig.add_axes([0.035, 0.22, 0.008, 0.5])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([-amp, 0, amp])
    cb.set_ticklabels([f"{-amp * 1e3:.1f}", "0", f"{amp * 1e3:.1f}"])
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.ax.yaxis.set_ticks_position("left")
    cax.set_title(r"$10^{3}\,\delta r/\bar r$", fontsize=6, pad=3)

    # ---------------------------------------------------------------- (b) circulation
    ax = fig.add_axes([0.335, 0.06, 0.30, 0.86])
    rho, ux, uy = (d[k].astype(float) for k in ("rho2", "ux2", "uy2"))
    L = rho.shape[0]
    cy, cx = d["centre2"]
    R = float(d["R2"])
    x = np.arange(L) - cx
    y = np.arange(L) - cy
    jx, jy = rho * ux, rho * uy
    X, Y = np.meshgrid(x, y)
    rr = np.hypot(X, Y)
    # normal mass flux on the interface: positive outward (evaporation)
    jr = (jx * X + jy * Y) / np.maximum(rr, 1e-9)
    ax.contourf(X, Y, rho, levels=[0, float(d["level2"]), 10], colors=["white", "#e6eef7"])
    speed = np.hypot(ux, uy)
    # closed streamlines of the mass flux, seeded along the bisector of each of the eight cells
    seeds = [(f * R * math.cos(a), f * R * math.sin(a))
             for a in (math.pi / 8 + k * math.pi / 4 for k in range(8)) for f in (0.45, 0.62, 0.74, 1.15, 1.35)]
    ax.streamplot(x, y, jx, jy, start_points=seeds, color="0.4", linewidth=0.55, arrowsize=0.6,
                  integration_direction="both", broken_streamlines=False, density=4)
    th = np.linspace(0, 2 * math.pi, 721)
    from scipy.ndimage import map_coordinates

    # cos4 amplitude of the normal mass flux just outside the layer (positive outward = evaporation);
    # on the interface itself interpolation across the density jump is unreliable, so the ring shows
    # the fitted cos4 pattern
    rv = R + 3.0
    jr_v = map_coordinates(jr, [cy + rv * np.sin(th[:-1]), cx + rv * np.cos(th[:-1])], order=1)
    m4 = 2 * np.mean(jr_v * np.cos(4 * th[:-1]))
    pattern = m4 * np.cos(4 * th)
    pts = np.c_[R * np.cos(th), R * np.sin(th)]
    from matplotlib.collections import LineCollection

    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(seg, cmap="RdBu_r", norm=TwoSlopeNorm(0, -abs(m4), abs(m4)), linewidth=2.8)
    lc.set_array(0.5 * (pattern[:-1] + pattern[1:]))
    ax.add_collection(lc)
    a4 = float(d["a4"])
    ex2 = 0.07 / abs(a4)
    shape = R * (1 + ex2 * a4 * np.cos(4 * th))
    ax.plot(shape * np.cos(th), shape * np.sin(th), color="k", lw=0.7, ls="--")
    h = 1.75 * R
    ax.set_xlim(-h, h); ax.set_ylim(-h, h)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color("0.6")
    box = dict(fc="white", ec="none", pad=0.8, alpha=0.9)
    sgn = np.sign(m4)  # m4 < 0: condensation on the axes
    ax_lab, dg_lab = ("condensation", "evaporation") if sgn < 0 else ("evaporation", "condensation")
    ax_col, dg_col = (BLUE, RED) if sgn < 0 else (RED, BLUE)
    ax.annotate(ax_lab, xy=(R * 1.03, 0), xytext=(R * 1.25, -0.6 * R), color=ax_col, fontsize=7,
                ha="center", va="top", bbox=box, arrowprops=dict(arrowstyle="-", color=ax_col, lw=0.6))
    q = R / math.sqrt(2)
    ax.annotate(dg_lab, xy=(q * 1.03, q * 1.03), xytext=(R * 0.55, R * 1.45), color=dg_col, fontsize=7,
                ha="center", va="bottom", bbox=box, arrowprops=dict(arrowstyle="-", color=dg_col, lw=0.6))
    ax.text(0, 0, "liquid", ha="center", va="center", fontsize=7, color="0.3",
            bbox=dict(fc="#e6eef7", ec="none", pad=0.8))
    ax.text(-h * 0.93, -h * 0.93, "vapor", ha="left", va="bottom", fontsize=7, color="0.3", bbox=box)
    fig.text(0.335, 0.94, "(b)")
    fig.text(0.485, 0.94, rf"D2Q9, $R={R:.0f}$, $\Lambda=1/2$, $a_4R={a4 * R:.3f}$", ha="center", fontsize=7)

    # ---------------------------------------------------------------- (c) chain
    ax = fig.add_axes([0.655, 0.0, 0.345, 1.0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.text(0.655, 0.94, "(c)")
    boxes = [
        ("1  Flat interfaces: only an axis-normal one\n"
         "can be at rest; other orientations carry a\n"
         r"steady flow and a $\Lambda$-dependent coexistence"),
        (r"2  A density at rest has the form $f(x)+h(y)$;" "\n"
         "a drop has not, so mass circulates, with\n"
         r"normal flux $\propto\cos4\theta$, through both phases"),
        ("3  The interface layer balances the viscous\n"
         "stress of this flow; in 2D its tension drops out:\n"
         r"$a_4=-\nu(m_l+m_v)/2\sigma-Z_4/\sigma R$"),
        ("4  Size-independent flux $m_4$ from flat interfaces:\n"
         r"$B=-\nu m_4/\sigma$; the $1/R$ flux and the surface"
         "\nof tension $Z_4$ give the displacement $A$"),
    ]
    ys = [0.83, 0.595, 0.36, 0.125]
    for i, (txt, yc) in enumerate(zip(boxes, ys)):
        ax.add_patch(FancyBboxPatch((0.02, yc - 0.085), 0.96, 0.17, boxstyle="round,pad=0.008,rounding_size=0.02",
                                    fc="#f4f4f4" if i % 2 == 0 else "#eef3f9", ec="0.55", lw=0.5))
        ax.text(0.5, yc, txt, ha="center", va="center", fontsize=6.6, linespacing=1.25)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((0.5, yc - 0.088), (0.5, ys[i + 1] + 0.088), arrowstyle="-|>",
                                         mutation_scale=7, color="0.3", lw=0.7))
    fig.savefig(FIG, dpi=400)
    print("wrote", FIG)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        OUT.parent.mkdir(parents=True, exist_ok=True)
        extract(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    else:
        plot()
