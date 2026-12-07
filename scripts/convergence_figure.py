"""Convergence in 1/R (Sec. "Convergence in 1/R") -> manuscript/figs/convergence.pdf.

For each Lambda: a4 R - B R with B fixed to its closure value, against 1/R.
  symbols   drops R = 20-60 (bigbox2_summary.json)
  crosses   inner problem with the drops' measured liquid pressure at each R (fixedB_compare.json)
  line      Eq. (mR) with the drops' liquid tangential velocity V(R) as the only drop input; beyond R = 60 V(R) is
            extrapolated quadratically (solid) or linearly (band edge) in 1/R
  star      the asymptotic A_inf with no drop input (closed_A.json)
All predictions use sigma = 0.0636 (they were computed with 0.059 and scale as 1/sigma).
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "closure"
sys.path.insert(0, str(ROOT / "scripts"))
from large_drop_figures import COLS, LAB, MARK  # noqa: E402  (same colors and markers as the other large-drop figures)

NU, S0, G, RHO_L = 1 / 6, 0.059, -5.5, 2.2477
F = 0.059 / 0.0636
CL2 = 1 / 3 + G / 3 * (1 - np.exp(-RHO_L)) * np.exp(-RHO_L)
g = np.linspace(0, np.pi / 4, 4001)


def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]])
    w = np.concatenate([v[::-1], v, v[::-1]])
    o = np.argsort(t)
    return np.interp(g, t[o], w[o])


avg = lambda x: np.trapezoid(x, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda x: 2 * np.trapezoid(x * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731


def kin(K, h0):
    h = K * h0
    h = h - avg(h) / avg(K) * K
    return amp4(h)


def model(lam):
    """Inner-problem coefficients of Eq. (mR), as in scripts/feedback_predict.py."""
    q = 2 * lam
    C = json.load(open(D / f"curved2_{lam}.json"))["rows"]
    th = np.array([r["theta"] for r in C])
    K, Gm = ext(th, np.array([r["K"] for r in C])), ext(th, np.array([r["Gamma"] for r in C]))
    sl = q * amp4(ext(th, np.array([r["dJ_l"] for r in C])))
    CM = json.load(open(D / f"cmoment_{lam}.json"))["rows"]
    Z4 = amp4(ext(np.array([r["theta"] for r in CM]), np.array([r["M"] for r in CM])))
    m0 = json.load(open(D / f"curved_{lam}.json"))["m4_O1"]
    return dict(sl=sl, Z4=Z4, m0=m0, m1G=q * kin(K, -Gm), alpha=q * kin(K, np.cos(4 * g)) * (-10 * NU / CL2),
                Bcl=-NU * m0 / S0 * F)


def a4R(p, R, V):
    m = (p["m0"] + (p["m1G"] + p["alpha"] * RHO_L * V) / R + p["alpha"] * p["sl"] / R**2) / (1 - p["alpha"] / R)
    return F * (-NU * R * m / S0 - p["Z4"] / S0)


def main():
    mpl.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in", "savefig.bbox": "tight",
                         "savefig.pad_inches": 0.02})
    big = {round(x["Lambda"], 4): x for x in json.load(open(D / "bigbox2_summary.json"))}
    ft = {round(x["Lambda"], 4): x for x in json.load(open(D / "finiteR_tangential.json"))}
    fb = {round(x["Lambda"], 4): x for x in json.load(open(D / "fixedB_compare.json"))}
    ca = {round(x["Lambda"], 4): x for x in json.load(open(D / "closed_A.json"))}
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True, gridspec_kw={"wspace": 0.08})
    xs = np.linspace(1e-4, 0.052, 300)
    report = {}
    for ax, lam in zip(axs, (0.125, 0.1667, 0.25, 0.35)):
        c = COLS[lam]
        p = model(lam)
        b, t = big[lam], ft[lam]
        R = np.array(b["R"])
        V = np.array(t["Vl_meas"])
        cq, cl = np.polyfit(1 / R, V, 2), np.polyfit(1 / R, V, 1)
        Rs = 1 / xs
        yq = a4R(p, Rs, np.polyval(cq, xs)) - p["Bcl"] * Rs
        yl = a4R(p, Rs, np.polyval(cl, xs)) - p["Bcl"] * Rs
        inside = xs >= 1 / R.max()
        ax.axvspan(1 / 240, 1 / 120, color="0.92", lw=0)
        ax.fill_between(xs[~inside], yq[~inside], yl[~inside], color=c, alpha=0.18, lw=0)
        ax.plot(xs, yq, color=c, lw=1.0)
        meas = np.array(b["a4R"]) - p["Bcl"] * R
        ax.plot(1 / R, meas, MARK[lam], color=c, ms=4.5, mfc="white", mew=0.9, zorder=4)
        ax.plot(1 / R, F * np.array(fb[lam]["A_pred_R"]), "x", color="0.25", ms=4, mew=0.8, zorder=5)
        Ainf = F * ca[lam]["A_closed"]
        ax.plot(0, Ainf, "*", color=c, ms=8, mec="k", mew=0.4, clip_on=False, zorder=6)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xlim(0, 0.052)
        ax.set_xticks([0, 0.02, 0.04])
        ax.set_xlabel(r"$1/R$")
        ax.set_title(LAB[lam], fontsize=8, pad=3)
        report[lam] = dict(
            drops=meas.round(4).tolist(),
            selfcons_err=(a4R(p, R, V) - np.array(b["a4R"])).round(4).tolist(),
            pressure_err=(F * np.array(fb[lam]["a4R_pred"]) - np.array(b["a4R"])).round(4).tolist(),
            big_quad=[float(np.round(a4R(p, r, np.polyval(cq, 1 / r)) - p["Bcl"] * r, 4)) for r in (120, 240)],
            big_lin=[float(np.round(a4R(p, r, np.polyval(cl, 1 / r)) - p["Bcl"] * r, 4)) for r in (120, 240)],
            limit_quad=float(np.round(yq[0], 4)), A_closed=round(Ainf, 4))
    axs[0].set_ylabel(r"$a_4R-B\,R$")
    axs[0].set_ylim(-0.03, 0.03)
    axs[0].text(1 / 175, -0.027, r"$R=120$--$240$", ha="left", va="bottom", fontsize=6.3, color="0.4")
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color="0.3", marker="o", ls="", ms=4.5, mfc="white", mew=0.9),
         Line2D([], [], color="0.25", marker="x", ls="", ms=4, mew=0.8),
         Line2D([], [], color="0.3", lw=1.0),
         Line2D([], [], color="0.6", marker="*", ls="", ms=8, mec="k", mew=0.4)]
    fig.legend(h, ["drops", "inner problem, measured pressure", "Eq. (mR), drops' liquid velocity",
                   r"$A_\infty$, no drop input"], loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, fontsize=7,
               frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(ROOT / "manuscript" / "figs" / "convergence.pdf")
    json.dump(report, open(D / "convergence_figure.json", "w"), indent=1)
    for k, v in report.items():
        print(k, v)


if __name__ == "__main__":
    main()
