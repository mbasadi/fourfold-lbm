"""Deformed drops in two and three dimensions, and the steady flow of a D2Q9 drop.

  extract:  python scripts/mechanism_figure.py extract d3.bin 64 d2.bin 96
            (fields from solver/sc3d and solver/sc2d at TRT Lambda = 0.5, tau+ = 1, G = -5.5;
             writes data/mechanism/fields.npz, small enough to commit)
  plot:     python scripts/mechanism_figure.py            -> manuscript/figs/mechanism.pdf, manuscript/figs/flow.pdf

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
OUT = ROOT / "data" / "mechanism" / "fields.npz"
FIG = ROOT / "manuscript" / "figs" / "mechanism.pdf"
FLOW = ROOT / "manuscript" / "figs" / "flow.pdf"
RED, BLUE = "#b2312c", "#1f5fa8"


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


def style():
    mpl.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6, "savefig.pad_inches": 0.02})


def sphere(fig, d):
    ax = fig.add_axes([0.47, 0.03, 0.53, 0.94], projection="3d")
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
    light = np.array([0.55, 0.35, 0.75])
    light /= np.linalg.norm(light)
    lum = 0.72 + 0.28 * np.clip(nrm @ light, 0, 1)
    col = cmap(norm(delta))
    col[..., :3] *= lum[..., None]
    ax.plot_surface(X, Y, Z, facecolors=col, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, rasterized=True)
    for v, lab in (((1, 0, 0), "$x$"), ((0, 1, 0), "$y$"), ((0, 0, 1), "$z$")):
        v = np.array(v, float)
        ax.plot(*np.c_[v * 1.25, v * 1.6], color="k", lw=0.8)
        ax.text(*(v * 1.75), lab, ha="center", va="center")
    ax.view_init(elev=24, azim=35)
    ax.set_box_aspect((1, 1, 1))
    lim = 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_axis_off()
    fig.text(0.50, 0.94, "(b)")
    fig.text(0.735, 0.03, rf"$R={float(d['R3']):.0f}$, $\times{ex:.0f}$", ha="center", fontsize=7)
    cax = fig.add_axes([0.56, 0.24, 0.014, 0.48])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_ticks([-amp, 0, amp])
    cb.set_ticklabels([f"{-amp * 1e3:.1f}", "0", f"{amp * 1e3:.1f}"])
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.ax.yaxis.set_ticks_position("left")
    cax.set_title(r"$10^{3}\,\delta r/\bar r$", fontsize=6, pad=3)


def circle(fig, d):
    ax = fig.add_axes([0.0, 0.10, 0.47, 0.82])
    R, a4 = float(d["R2"]), float(d["a4"])
    ex = 0.07 / abs(a4)
    th = np.linspace(0, 2 * math.pi, 721)
    r = R * (1 + ex * a4 * np.cos(4 * th))
    ax.fill(r * np.cos(th), r * np.sin(th), fc="#e6eef7", ec=BLUE, lw=1.3)
    ax.plot(R * np.cos(th), R * np.sin(th), color="k", lw=0.8, ls="--")
    h = 1.3 * R
    k = np.arange(-math.floor(h / 2) * 2, h, 2)
    X, Y = np.meshgrid(k, k)
    ax.scatter(X, Y, s=0.7, color="0.55", lw=0, zorder=0)
    ax.text(0, 0, "liquid", ha="center", va="center", fontsize=7.5, color="0.3")
    ax.text(-h * 0.97, -h * 0.97, "vapor", ha="left", va="bottom", fontsize=7.5, color="0.3", bbox=dict(fc="white", ec="none", pad=0.8))
    ax.set_xlim(-h, h)
    ax.set_ylim(-h, h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.01, 0.94, "(a)")
    fig.text(0.235, 0.03, rf"$R={R:.0f}$, $\times{ex:.0f}$", ha="center", fontsize=7)


def flow(d):
    from matplotlib.collections import LineCollection
    from scipy.ndimage import map_coordinates

    fig = plt.figure(figsize=(3.0, 3.0))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    rho, ux, uy = (d[k].astype(float) for k in ("rho2", "ux2", "uy2"))
    L = rho.shape[0]
    cy, cx = d["centre2"]
    R = float(d["R2"])
    x, y = np.arange(L) - cx, np.arange(L) - cy
    jx, jy = rho * ux, rho * uy
    X, Y = np.meshgrid(x, y)
    jr = (jx * X + jy * Y) / np.maximum(np.hypot(X, Y), 1e-9)  # normal mass flux, positive outward (evaporation)
    ax.contourf(X, Y, rho, levels=[0, float(d["level2"]), 10], colors=["white", "#e6eef7"])
    # closed streamlines of the mass flux, seeded along the bisector of each of the eight cells
    seeds = [(f * R * math.cos(a), f * R * math.sin(a))
             for a in (math.pi / 8 + k * math.pi / 4 for k in range(8)) for f in (0.45, 0.62, 0.74, 1.15, 1.35)]
    ax.streamplot(x, y, jx, jy, start_points=seeds, color="0.4", linewidth=0.6, arrowsize=0.7,
                  integration_direction="both", broken_streamlines=False, density=4)
    th = np.linspace(0, 2 * math.pi, 721)
    # cos4 amplitude of the normal mass flux just outside the layer (positive outward = evaporation);
    # on the interface itself interpolation across the density jump is unreliable, so the ring shows
    # the fitted cos4 pattern
    rv = R + 3.0
    jr_v = map_coordinates(jr, [cy + rv * np.sin(th[:-1]), cx + rv * np.cos(th[:-1])], order=1)
    m4 = 2 * np.mean(jr_v * np.cos(4 * th[:-1]))
    pattern = m4 * np.cos(4 * th)
    pts = np.c_[R * np.cos(th), R * np.sin(th)]
    lc = LineCollection(np.stack([pts[:-1], pts[1:]], axis=1), cmap="RdBu_r", norm=TwoSlopeNorm(0, -abs(m4), abs(m4)), linewidth=3.2)
    lc.set_array(0.5 * (pattern[:-1] + pattern[1:]))
    ax.add_collection(lc)
    h = 1.75 * R
    ax.set_xlim(-h, h)
    ax.set_ylim(-h, h)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
        s.set_color("0.6")
    box = dict(fc="white", ec="none", pad=0.8, alpha=0.9)
    lab = ("condensation", "evaporation") if m4 < 0 else ("evaporation", "condensation")
    col = (BLUE, RED) if m4 < 0 else (RED, BLUE)
    ax.annotate(lab[0], xy=(R * 1.03, 0), xytext=(R * 1.25, -0.55 * R), color=col[0], fontsize=8, ha="center", va="top", bbox=box,
                arrowprops=dict(arrowstyle="-", color=col[0], lw=0.6))
    q = R / math.sqrt(2)
    ax.annotate(lab[1], xy=(q * 1.03, q * 1.03), xytext=(R * 0.55, R * 1.45), color=col[1], fontsize=8, ha="center", va="bottom", bbox=box,
                arrowprops=dict(arrowstyle="-", color=col[1], lw=0.6))
    ax.text(0, 0, "liquid", ha="center", va="center", fontsize=8, color="0.3", bbox=dict(fc="#e6eef7", ec="none", pad=0.8))
    ax.text(-h * 0.95, -h * 0.95, "vapor", ha="left", va="bottom", fontsize=8, color="0.3", bbox=box)
    fig.savefig(FLOW)
    print("wrote", FLOW, f"R = {R:.2f}, a4 R = {float(d['a4']) * R:.3f}")


def plot():
    style()
    d = np.load(OUT)
    fig = plt.figure(figsize=(3.4, 2.05))
    circle(fig, d)
    sphere(fig, d)
    fig.savefig(FIG, dpi=400)
    print("wrote", FIG)
    flow(d)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        OUT.parent.mkdir(parents=True, exist_ok=True)
        extract(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    else:
        plot()
