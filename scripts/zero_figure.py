"""What sets the zero Lambda* (Sec. "What sets the zero") -> manuscript/figs/zero.pdf.
 (a) Lambda* against G: formula from the equation of state, exact flat states, drops
 (b) difference between the exact zero and the formula against 1/W^2, W the interface width
 (c) a4 of drops with two sixth-order stencils that share the axis-normal interface, against 1/R, with the predicted limits
Data: data/closure/zero_formula.json, stencil_drops.json (theory/zero_formula.py, scripts/stencil_drops.py)."""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "theory")]
from large_drop_figures import COLS  # noqa: E402  (also sets the style)
from zero_formula import formula  # noqa: E402

Z = json.load(open(ROOT / "data/closure/zero_formula.json"))
D = json.load(open(ROOT / "data/closure/stencil_drops.json"))["fits"]
S = {"0": ("k", "o", "fourth order"), "6": (COLS[0.125], "s", "sixth"), "8": (COLS[0.35], "D", "eighth")}
DROPS = {-5.0: (0.158, 0.001), -5.5: (0.200, 0.002), -5.8: (0.255, 0.003)}  # zeros of B (scripts/extraction.py)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={"wspace": 0.55})
x = np.linspace(-5.9, -4.15, 36)
a.plot(x, [formula(v)["zero"] for v in x], "k-", lw=1.0, label="equation of state")
a.axhline(0.1, color=COLS[0.125], lw=1.0, ls="--")
for st, (col, m, lab) in S.items():
    v = sorted((o for o in Z.values() if o["stencil"] == st), key=lambda o: o["G"])
    a.plot([o["G"] for o in v], [o["zero"] for o in v], m, color=col, ms=3.8, mfc="white", mew=0.9, label=lab, zorder=6)
    y, w = np.array([o["zero"] - o["formula"]["zero"] for o in v]), np.array([o["formula"]["width"] ** -2 for o in v])
    b.plot(w, y, m, color=col, ms=3.8, mfc="white", mew=0.9)
    if st == "0":  # proportional to 1/W^2, fitted to the three widest interfaces
        k = np.argsort(w)[:3]
        b.plot([0, 0.17], [0, 0.17 * (y[k] * w[k]).sum() / (w[k] ** 2).sum()], color=col, lw=0.8, ls=":")
a.errorbar(list(DROPS), [v[0] for v in DROPS.values()], [v[1] for v in DROPS.values()], fmt="*", color="#c77c1e", ms=9, elinewidth=0.8, label="drops", zorder=4)
a.set(xlabel=r"$G$", ylabel=r"$\Lambda^\ast$", xlim=(-5.95, -4.1), ylim=(0.06, 0.36))
a.legend(fontsize=6.2, frameon=False, loc="upper right", handlelength=1.4, labelspacing=0.3)
b.axhline(0, color="0.6", lw=0.5)
b.set(xlabel=r"$1/W^2$", ylabel=r"$\Lambda^\ast-\Lambda_0^\ast$", xlim=(0, 0.17), ylim=(-0.05, 0.04))
for st, m, fc in (("6", "s", COLS[0.125]), ("6p", "s", "white")):
    for lam, y0 in ((0.25, 0), (0.125, 0)):
        o = [f for f in D if (f["stencil"], f["Lambda"]) == (st, lam)][0]
        q, y = 1 / np.array(o["R"]), np.array(o["B"]["y"]) * 1e4
        P = np.polyfit(q, y, 3)
        t = np.linspace(0, q.max(), 50)
        c.plot(t, np.polyval(P, t), color=COLS[0.125], lw=0.8, ls="-" if st == "6" else "--")
        c.errorbar(q, y, np.array(o["B"]["se"]) * 1e4, fmt=m, color=COLS[0.125], mfc=fc, mew=0.9, ms=3.8, elinewidth=0.8, label=(r"sixth order" if st == "6" else r"same, isotropic $\mathsf{P}$") if lam == 0.25 else None)
        c.plot([0], [o["B_pred"] * 1e4], "*", color="k", ms=6.5, clip_on=False, zorder=6, label="predicted" if (st, lam) == ("6p", 0.25) else None)
c.axhline(0, color="0.6", lw=0.5)
c.text(0.049, 18.5, r"$\Lambda=1/4$", fontsize=7, ha="right")
c.text(0.049, 1.0, r"$\Lambda=1/8$", fontsize=7, ha="right")
c.set(xlabel=r"$1/R$", ylabel=r"$a_4^{\rm eq}\ (10^{-4})$", xlim=(0, 0.052), ylim=(-9, 28))
c.legend(fontsize=6.2, frameon=False, loc="upper right", handletextpad=0.3, labelspacing=0.3)
for ax, t in zip((a, b, c), "abc"):
    ax.set_title(f"({t})", loc="left", fontsize=8)
fig.savefig(ROOT / "manuscript/figs/zero.pdf")
