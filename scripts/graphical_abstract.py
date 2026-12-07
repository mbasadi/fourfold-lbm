"""Graphical abstract: measured drop shapes before and after the remedies of the paper.

  3D (D3Q19, R = 13, G = -5.5, TRT tau+ = 1): Lambda = 1/2 versus Lambda = 0.3, the zero of the size-independent
     anisotropy B measured on spheres; the 3D solver has only the D3Q19 force stencil, so only Lambda changes.
  2D (D2Q9, R = 20, G = -5.5): BGK tau = 1 with the D2Q9 force stencil versus TRT Lambda = 1/6 with the
     eighth-order force stencil (both remedies of the paper).
Within each pair the deviation is magnified by the same factor and drawn on the same color scale.

  extract:  python scripts/graphical_abstract.py extract 3D_before.bin 3D_after.bin 64 2D_before.bin 2D_after.bin 96
            -> data/mechanism/abstract.npz
  plot:     python scripts/graphical_abstract.py -> manuscript/figs/graphical_abstract.{pdf,png}

Runs (solver/):
  TRT_LAMBDA=0.5 sc3d 64 64 13.3 32 32 32 40000 ...   TRT_LAMBDA=0.3 sc3d 64 64 13.3 32 32 32 20000 ...
  sc2d 96 20.3 48 48 80000 ...                         FORCE_STENCIL=8 TRT_LAMBDA=1/6 sc2d 96 20.3 48 48 100000 ...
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
OUT = ROOT / "data" / "mechanism" / "abstract.npz"
FIG = ROOT / "manuscript" / "figs" / "graphical_abstract"


def sphere(path, L):
    import an3d
    import isotropy as iso
    from scipy.ndimage import spline_filter

    rho = an3d.load(path, L)[0]
    o = an3d.measure(rho)
    c = iso.periodic_centroid(np.clip(rho - o["level"], 0, None))
    th = np.linspace(0, math.pi, 91)
    ph = np.linspace(0, 2 * math.pi, 181)
    T, P = np.meshgrid(th, ph, indexing="ij")
    dirs = np.stack(((np.cos(T)).ravel(), (np.sin(T) * np.sin(P)).ravel(), (np.sin(T) * np.cos(P)).ravel()), 1)
    coef = spline_filter(rho, order=3, mode="grid-wrap")
    rad = iso.ray_radii(coef, c, dirs, o["level"], o["Req"], True)
    w = np.sin(T).ravel()
    A = np.column_stack((np.ones(w.size), dirs))
    sol = np.linalg.lstsq(A * w[:, None] ** 0.5, rad * w**0.5, rcond=None)[0]
    delta = ((rad - A[:, 1:] @ sol[1:]) / sol[0] - 1).reshape(T.shape)
    return delta, o["c4"] * o["Req"], o["Req"]


def circle(path, L):
    import an
    import isotropy as iso
    from scipy.ndimage import spline_filter

    rho = an.load(path, L)[0]
    o = an.measure(rho)
    th = np.linspace(0, 2 * math.pi, 721)
    dirs = np.stack((np.sin(th), np.cos(th)), 1)  # array axes (y, x)
    coef = spline_filter(rho, order=3, mode="grid-wrap")
    rad = iso.ray_radii(coef, np.array(o["centre"], float), dirs, o["level"], o["Req"], True)
    return rad / rad[:-1].mean() - 1, o["a4"] * o["Req"], o["Req"]


def extract(b3, a3, L3, b2, a2, L2):
    d3b, c4b, R3 = sphere(b3, L3)
    d3a, c4a, _ = sphere(a3, L3)
    d2b, a4b, R2b = circle(b2, L2)
    d2a, a4a, R2a = circle(a2, L2)
    np.savez_compressed(OUT, d3b=d3b, d3a=d3a, c4b=c4b, c4a=c4a, R3=R3, d2b=d2b, d2a=d2a, a4b=a4b, a4a=a4a,
                        R2b=R2b, R2a=R2a)
    print(f"3D c4R {c4b:+.4f} -> {c4a:+.4f};  2D a4R {a4b:+.4f} -> {a4a:+.4f}")


def plot():
    d = np.load(OUT)
    mpl.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm"})
    cmap = plt.get_cmap("RdBu_r")
    fig = plt.figure(figsize=(8.0, 3.3))
    fig.text(0.5, 0.965, "Fourfold deformation of pseudopotential lattice Boltzmann drops", ha="center", va="top",
             fontsize=11, weight="bold")
    fig.text(0.5, 0.885, "a steady evaporation–condensation cycle, reduced by choosing the TRT parameter "
             r"$\Lambda$ and a more isotropic force", ha="center", va="top", fontsize=8.5, color="0.25")

    # ---- 3D pair
    amp3 = np.abs(d["d3b"]).max()
    ex3 = 0.2 / amp3
    norm3 = TwoSlopeNorm(0, -amp3, amp3)
    th = np.linspace(0, math.pi, 91)
    ph = np.linspace(0, 2 * math.pi, 181)
    T, P = np.meshgrid(th, ph, indexing="ij")
    light = np.array([0.55, 0.35, 0.75])
    light /= np.linalg.norm(light)
    for i, (key, lab, c4) in enumerate((("d3b", r"$\Lambda=1/2$", d["c4b"]), ("d3a", r"$\Lambda=0.3\approx\Lambda^\ast$",
                                                                             d["c4a"]))):
        ax = fig.add_axes([0.0 + 0.215 * i, 0.08, 0.25, 0.7], projection="3d")
        delta = d[key]
        r = 1 + ex3 * delta
        X, Y, Z = r * np.sin(T) * np.cos(P), r * np.sin(T) * np.sin(P), r * np.cos(T)
        tu = np.stack([np.gradient(q, axis=0) for q in (X, Y, Z)], -1)
        tv = np.stack([np.gradient(q, axis=1) for q in (X, Y, Z)], -1)
        nrm = np.cross(tu, tv)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
        nrm *= np.sign(np.sum(nrm * np.stack((X, Y, Z), -1), axis=-1, keepdims=True))
        col = cmap(norm3(delta))
        col[..., :3] *= (0.72 + 0.28 * np.clip(nrm @ light, 0, 1))[..., None]
        ax.plot_surface(X, Y, Z, facecolors=col, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
                        rasterized=True)
        ax.view_init(elev=24, azim=35)
        ax.set_box_aspect((1, 1, 1))
        for s in "xyz":
            getattr(ax, f"set_{s}lim")(-1.12, 1.12)
        ax.set_axis_off()
        ax.text2D(0.5, 0.13, lab + "\n" + rf"$c_4R={float(c4):.3f}$" + ("" if i == 0 else "\n(the $1/R$ part remains)"), transform=ax.transAxes, ha="center",
                  va="top", fontsize=8.5)
    fig.text(0.233, 0.795, "3D (D3Q19): choose $\\Lambda$", ha="center", fontsize=8.5, weight="bold")
    fig.text(0.233, 0.43, "→", ha="center", va="center", fontsize=20, color="0.3")

    # ---- 2D pair
    amp2 = np.abs(d["d2b"]).max()
    ex2 = 0.15 / amp2
    norm2 = TwoSlopeNorm(0, -amp2, amp2)
    t = np.linspace(0, 2 * math.pi, 721)
    from matplotlib.collections import LineCollection

    labs = (("d2b", "BGK $\\tau=1$, D2Q9 force", d["a4b"]),
            ("d2a", "TRT $\\Lambda=1/6$, 8th-order force", d["a4a"]))
    for i, (key, lab, a4) in enumerate(labs):
        ax = fig.add_axes([0.52 + 0.245 * i, 0.12, 0.22, 0.62])
        delta = d[key]
        r = 1 + ex2 * delta
        x, y = r * np.cos(t), r * np.sin(t)
        ax.fill(x, y, color="#e6eef7", lw=0)
        ax.plot(np.cos(t), np.sin(t), color="0.55", lw=0.6, ls="--")
        seg = np.stack([np.c_[x[:-1], y[:-1]], np.c_[x[1:], y[1:]]], 1)
        lc = LineCollection(seg, cmap=cmap, norm=norm2, linewidth=3.2)
        lc.set_array(0.5 * (delta[:-1] + delta[1:]))
        ax.add_collection(lc)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(0.5, -0.02, lab + "\n" + rf"$a_4R={float(a4):.3f}$", transform=ax.transAxes, ha="center", va="top",
                fontsize=8.5)
    fig.text(0.757, 0.795, "2D (D2Q9): choose $\\Lambda$ and the force stencil", ha="center", fontsize=8.5,
             weight="bold")
    fig.text(0.757, 0.43, "→", ha="center", va="center", fontsize=20, color="0.3")
    fig.add_artist(plt.Line2D([0.49, 0.49], [0.06, 0.82], color="0.8", lw=0.6))
    fig.text(0.995, 0.005, f"Measured steady drops, $G=-5.5$; 3D $R=13$, 2D $R=20$. Deviation from round magnified "
             f"\u00d7{ex3:.0f} (3D) and \u00d7{ex2:.0f} (2D), the same within each pair.", ha="right", va="bottom",
             fontsize=6.5, color="0.4")
    fig.savefig(FIG.with_suffix(".pdf"), dpi=300)
    fig.savefig(FIG.with_suffix(".png"), dpi=300)
    print("wrote", FIG.with_suffix(".png"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6], int(sys.argv[7]))
    else:
        plot()
