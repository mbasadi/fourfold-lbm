"""Finite-size part of the shape from the expansion in the lattice anisotropy (theory/round_drop.py) -> manuscript/figs/round_drop.pdf
(a) R (a4 - B) at G = -5.5: drops (symbols) and theory (lines), B from flat interfaces in both
(b) the same for all large-drop averages, measured against predicted
(c) the parts of a4 due to the force stencil and to the collision, Lambda = 1/4
(d) a4 R of small drops for mixed force stencils; the coefficient A is the intercept of a line through each set"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from large_drop_figures import COLS, LAB, MARK  # noqa: E402  (also sets the style)

cases = json.load(open(ROOT / "data/closure/round_drop.json"))


def pred(c):
    return np.array([o["a4"] for o in c["theory"]]) - c["limit"]["a4"][0]


fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.15), gridspec_kw=dict(wspace=0.52, left=0.06, right=0.995, bottom=0.2, top=0.9))
a, b, c, d = axs
for q in cases:
    if q["kind"] != "large":
        continue
    R, y = np.array(q["R"]), np.array(q["R"]) * (np.array(q["a4"]) - q["B"])
    t = R * pred(q)
    if q["model"] == "G-5.5":
        lam = round(q["Lambda"], 4) if abs(q["Lambda"] - 1 / 6) > 1e-3 else 0.1667
        x = np.append(1 / R, 0)
        z = np.append(t, q["limit"]["a4"][1])
        s = np.linspace(0, x.max(), 200)
        a.plot(s, np.polyval(np.polyfit(x, z, 5), s), color=COLS[lam], lw=1)
        a.plot(1 / R, y, MARK[lam], color=COLS[lam], ms=4, mfc="white", mew=0.9, label=LAB[lam])
    st = q["model"][0] == "G"
    b.plot(t, y, "o" if st else "^", color="#1f5fa8" if st else "#c77c1e", ms=3.2, mfc="none", mew=0.7, label=None)
a.axhline(0, color="0.7", lw=0.5, zorder=0)
a.set(xlabel=r"$1/R$", xlim=(0, 0.053), ylim=(-0.017, 0.0375))
a.set_ylabel(r"$R\,(a_4-B)$", labelpad=1)
a.legend(fontsize=5.8, loc="upper left", handletextpad=0.1, borderaxespad=0.1, ncol=2, columnspacing=0.6)
v = np.array([-0.02, 0.034])
b.plot(v, v, "k:", lw=0.7)
b.plot([], [], "o", color="#1f5fa8", mfc="none", ms=3.2, label="lattice weights")
b.plot([], [], "^", color="#c77c1e", mfc="none", ms=3.2, label="other stencils")
b.set(xlabel=r"$R\,(a_4-B)$ predicted", xlim=v, ylim=v)
b.set_ylabel("measured", labelpad=1)
b.legend(fontsize=5.8, loc="upper left", handletextpad=0.1, borderaxespad=0.1)
w = next(q for q in cases if q["kind"] == "wide" and q["Lambda"] == 0.25)
R = np.array(w["R"])
F, C = (1e4 * np.array([o[k] for o in w["theory"]]) for k in ("aF", "aC"))
L = next(q for q in cases if q["kind"] == "large" and q["model"] == "G-5.5" and q["Lambda"] == 0.25)
for y, col, ls, name, yy in ((C, "#b2312c", "--", "collision", 30.5), (F, "#1f5fa8", "-.", "force", -13.5), (F + C, "k", "-", "sum", 14.5)):
    c.plot(R, y, color=col, ls=ls, lw=1.1)
    c.text(95, yy, name, fontsize=6.5, color="0.15")
c.plot(L["R"], 1e4 * np.array(L["a4"]), "o", ms=3.8, mfc="white", mec="k", mew=0.8)
c.axhline(0, color="0.7", lw=0.5, zorder=0)
c.set(xscale="log", xlabel=r"$R$", ylim=(-26, 38), xlim=(12, 330))
c.set_ylabel(r"$10^4a_4$", labelpad=-2)
c.set_xticks([20, 50, 100, 200], ["20", "50", "100", "200"])
c.minorticks_off()
for m, al, col, mk in (("m1", "1", "#2f7d3a", "s"), ("m0.5", "1/2", "#c77c1e", "^"), ("m-0.5", "-1/2", "#b2312c", "D")):
    q = next(q for q in cases if q["kind"] == "mix" and q["model"] == m)
    R = np.array(q["R"])
    t = R * np.array([o["contour"] for o in q["theory"]])
    d.plot(R, t, color=col, lw=1, label=rf"$\alpha={al}$")
    if m != "m-0.5":
        d.plot(R, R * np.array(q["a4"]), mk, color=col, ms=4, mfc="white", mew=0.9)
q = next(q for q in cases if q["kind"] == "small" and q["model"] == "G-5.5" and q["Lambda"] == 0.25)
R = np.array(q["R"])[:3]
d.plot(R, R * np.array([o["contour"] for o in q["theory"]])[:3], color="#1f5fa8", lw=1, label=r"$\alpha=0$")
d.plot(R, R * np.array(q["a4"])[:3], "o", color="#1f5fa8", ms=4, mfc="white", mew=0.9)
d.set(xlabel=r"$R$", ylim=(0.015, 0.062))
d.set_ylabel(r"$a_4R$", labelpad=1)
d.legend(fontsize=5.8, loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
for x, n in zip(axs, "abcd"):
    x.set_title(f"({n})", fontsize=8, loc="left", pad=3)
fig.savefig(ROOT / "manuscript/figs/round_drop.pdf")
fig.savefig("/tmp/round_drop.png", dpi=220)
