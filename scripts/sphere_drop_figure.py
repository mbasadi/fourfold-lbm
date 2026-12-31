"""Spheres: finite-size theory (theory/sphere_drop.py) and drops -> manuscript/figs/spheres.pdf
(a) mean c4 R against Lambda, spheres (symbols) and theory (lines)
(b) size-independent part: linear fit through R = 13 and 20 for spheres and theory, flat interfaces, and spheres minus the finite-size part"""
import json

import matplotlib.pyplot as plt
import numpy as np
from paper_figures import BLUE, DATA, FIGS, GREEN, GREY, RED, W1

cases = json.load(open(DATA / "closure/sphere_drop.json"))
nodes = json.load(open(DATA / "closure/sphere_nodes.json"))  # contour read at the lattice nodes (scripts/sphere_nodes.py)
lam = np.array([c["Lambda"] for c in cases])
fig, (a, b) = plt.subplots(2, 1, figsize=(W1, 3.9), sharex=True, gridspec_kw=dict(hspace=0.08))
fd, ft, sub, rows = [], [], [], {13: [], 20: [], 26: []}
for c in cases:
    R, y = np.array(c["R"]), np.array(c["c4R"])
    fin = np.array([o["contour"] for o in c["theory"]]) - c["limit"]["contour"][0]
    fin = fin + [[q["nodes"] for q in nodes if q["Lambda"] == c["Lambda"] and abs(q["R"] - r) < 1e-9][0] for r in R]
    t = (c["B_flat"] + fin) * R
    for r, u, v in zip(R, y, t):
        rows[min(rows, key=lambda q: abs(q - r))].append((c["Lambda"], u, v))
    fd.append((y[1] - y[0]) / (R[1] - R[0]))
    ft.append((t[1] - t[0]) / (R[1] - R[0]))
    sub.append(np.mean((y / R - fin)[R > 18]))
for (r, v), col, mk in zip(rows.items(), (GREY, BLUE, RED), "os^"):
    v = np.array(v)
    a.plot(v[:, 0], v[:, 2], "-", color=col, lw=1)
    a.plot(v[:, 0], v[:, 1], mk, color=col, ms=4, mfc="white", mew=0.9, label=rf"$R\approx{r}$")
a.axhline(0, color="0.8", lw=0.5, zorder=0)
a.set_ylabel(r"mean $c_4R$")
a.legend(fontsize=7, loc="upper left")
flat = np.array([c["B_flat"] for c in cases])
b.plot(lam, 1e4 * np.array(ft), "--", color=GREY, lw=1, label="linear fit, theory")
b.plot(lam, 1e4 * np.array(fd), "o", color=GREY, ms=4, mfc="white", mew=0.9, label="linear fit, spheres")
b.plot(lam, 1e4 * flat, "-", color=GREEN, lw=1, label="flat interfaces")
b.plot(lam, 1e4 * np.array(sub), "D", color=GREEN, ms=3.6, mfc="white", mew=0.9, label="spheres, finite-size part subtracted")
b.axhline(0, color="0.8", lw=0.5, zorder=0)
b.set(xlabel=r"$\Lambda$", ylim=(-11, 20))
b.set_ylabel(r"size-independent part $\times10^4$")
b.legend(fontsize=6.5, loc="upper left", handlelength=1.8, labelspacing=0.3)
for ax, s in ((a, "(a)"), (b, "(b)")):
    ax.text(0.97, 0.06, s, transform=ax.transAxes, ha="right")
fig.align_ylabels()
fig.savefig(FIGS / "spheres.pdf")
fig.savefig("/tmp/spheres.png", dpi=170)
