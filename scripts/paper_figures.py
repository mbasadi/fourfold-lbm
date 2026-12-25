"""Figures and derived numbers for the manuscript, from the committed data only.

Writes manuscript/figs/*.pdf and data/paper_numbers.json (zeros of B with bootstrap intervals).
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA, FIGS = ROOT / "data", ROOT / "manuscript" / "figs"
FIGS.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.size": 8,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)
W1 = 3.375  # PRE single column, inches
GREY, BLUE, RED, GREEN, ORANGE = "0.55", "#1f5fa8", "#b2312c", "#2f7d3a", "#c77c1e"
TOL = 2e-3


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def group_means(rows, key, value="a4R", snap="a4R_snap"):
    """Mean of `value` over the converged initial radii for each group key -> {key: (R mean, values)}."""
    g = defaultdict(list)
    for r in rows:
        if "error" in r or abs(r[value] - r[snap]) >= TOL:
            continue
        g[key(r)].append((r["Req"], r[value]))
    return g


def b_of_lambda(g, lams, rts, rng=None):
    """Slope B of mean(value) versus R for each Lambda; bootstrap over radii if rng is given."""
    Bs = []
    for lam in lams:
        R, m = [], []
        for rt in rts:
            pts = np.array(g[(lam, rt)])
            if rng is not None:
                pts = pts[rng.integers(0, len(pts), len(pts))]
            R.append(np.array(g[(lam, rt)])[:, 0].mean())
            m.append(pts[:, 1].mean())
        Bs.append(np.polyfit(R, m, 1)[0])
    return np.array(Bs)


def zero(lams, ys):
    k = np.where(np.diff(np.sign(ys)))[0]
    if not len(k):
        return np.nan
    k = k[0]
    return lams[k] + (lams[k + 1] - lams[k]) * (-ys[k]) / (ys[k + 1] - ys[k])


def zero_with_ci(g, lams, rts, n=2000):
    rng = np.random.default_rng(1)
    z0 = zero(lams, b_of_lambda(g, lams, rts))
    zs = np.array([zero(lams, b_of_lambda(g, lams, rts, rng)) for _ in range(n)])
    zs = zs[np.isfinite(zs)]
    return z0, np.percentile(zs, 16), np.percentile(zs, 84)


def main():
    flat = json.loads((DATA / "flat_states.json").read_text())
    pred = json.loads((DATA / "predict_B.json").read_text())
    axis_lo, axis_hi = pred["map1"]["axis_band"]
    numbers = {"axis_band": [axis_lo, axis_hi]}

    # ---- Fig. 1: steady flat interfaces versus Lambda -------------------------------------------
    lams = np.array(flat["lams"])
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    ax.axhspan(axis_lo, axis_hi, color="0.88", lw=0)
    ax.text(
        0.021,
        axis_hi + 0.0002,
        r"axis $(1,0)$: static band",
        fontsize=7,
        color="0.35",
        va="bottom",
    )
    for key, lab, col, ls in (
        ("11", r"$(1,1)$", BLUE, "-"),
        ("21", r"$(2,1)$", ORANGE, "--"),
        ("111", r"$(1,1,1)$, D3Q19", RED, ":"),
    ):
        ax.plot(lams, flat[key], ls, color=col, marker="o", ms=2.2, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\Lambda$")
    ax.set_ylabel(r"vapor density $\rho_v$")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_xlim(0.018, 2.5)
    fig.savefig(FIGS / "flat_states.pdf")
    plt.close(fig)

    # ---- Fig. 2: axis slab at rest versus diagonal slab with flow ----------------------------------
    pr = flat["profiles_Lambda_0.25"]
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(W1, 2.6), sharex=True, gridspec_kw={"hspace": 0.08}
    )
    for name, col, lab in (
        ("axis", GREY, r"normal $(1,0)$"),
        ("diag", BLUE, r"normal $(1,1)$"),
    ):
        p = pr[name]
        rho = np.array(p["rho"])
        # centre the interface where the density falls (liquid on the left) at 1.15
        k = next(i for i in range(len(rho) - 1) if rho[i] >= 1.15 > rho[i + 1])
        x = (np.arange(len(rho)) - k - (rho[k] - 1.15) / (rho[k] - rho[k + 1])) * p[
            "spacing"
        ]
        sel = (x > -8) & (x < 8)
        a1.plot(x[sel], np.array(p["rho"])[sel], "o-", ms=2, color=col, label=lab)
        a2.plot(x[sel], 1e3 * np.array(p["u_n"])[sel], "o-", ms=2, color=col)
    a1.set_ylabel(r"$\rho$")
    a1.legend(fontsize=7, loc="upper right")
    a2.set_ylabel(r"$10^3\,u_n$")
    a2.set_xlabel("distance along the normal")
    a2.axhline(0, color="0.7", lw=0.5)
    fig.savefig(FIGS / "slab_profiles.pdf")
    plt.close(fig)

    # ---- 2D map (G = -5.5, D2Q9 stencil): a4 R versus R, and A, B versus Lambda -------------------
    m1 = load(DATA / "map1" / "map.jsonl")
    g1 = group_means([r for r in m1 if r["taup"] == 1.0], lambda r: (r["lam"], r["rt"]))
    lams1 = sorted({k[0] for k in g1})
    rts1 = sorted({k[1] for k in g1})
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(2 * W1, 2.3), gridspec_kw={"wspace": 0.32}
    )
    cmap = plt.get_cmap("coolwarm")
    shown = [0.02, 0.0625, 0.1, 1 / 6, 0.25, 0.5625, 2.25]
    A1, B1 = [], []
    for lam in lams1:
        R = np.array([np.mean([p[0] for p in g1[(lam, rt)]]) for rt in rts1])
        m = np.array([np.mean([p[1] for p in g1[(lam, rt)]]) for rt in rts1])
        b, a = np.polyfit(R, m, 1)
        A1.append(a)
        B1.append(b)
        if any(abs(lam - s) < 1e-9 for s in shown):
            col = cmap((np.log(lam) - np.log(0.02)) / (np.log(2.25) - np.log(0.02)))
            a1.plot(R, m, "o", ms=3, color=col)
            rr = np.linspace(0, 42, 2)
            a1.plot(
                rr, a + b * rr, "-", color=col, lw=0.8, label=rf"$\Lambda={lam:.3g}$"
            )
    a1.axhline(0, color="0.7", lw=0.5)
    a1.set_xlim(0, 42)
    a1.set_xlabel(r"$R$")
    a1.set_ylabel(r"mean $a_4R$")
    a1.legend(fontsize=6, ncol=2, loc="upper left", bbox_to_anchor=(0.06, 1.0))
    a1.text(-0.16, 1.08, "(a)", transform=a1.transAxes, ha="left", va="top")
    a1.set_ylim(-0.23, 0.40)
    a2.plot(lams1, 1e3 * np.array(B1), "o-", color=BLUE, ms=3, label=r"$10^3B$")
    a2.plot(lams1, 10 * np.array(A1), "s--", color=GREY, ms=3, label=r"$10A$")
    a2.axhline(0, color="0.7", lw=0.5)
    a2.set_xscale("log")
    a2.set_xlabel(r"$\Lambda$")
    a2.legend(fontsize=7, loc="upper left")
    a2.text(-0.16, 1.08, "(b)", transform=a2.transAxes, ha="left", va="top")
    fig.savefig(FIGS / "map2d.pdf")
    plt.close(fig)
    z, lo, hi = zero_with_ci(g1, lams1, rts1)
    numbers["map1"] = {
        "Lambda_star": z,
        "ci68": [lo, hi],
        "A": dict(zip(map(str, lams1), A1)),
        "B": dict(zip(map(str, lams1), B1)),
    }

    # ---- variants (2D) and spheres (3D): B versus Lambda - Lambda*_predicted --------------------
    m23 = load(DATA / "map2" / "map.jsonl") + load(DATA / "map3" / "map.jsonl")
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    styles = {
        "map1": ("G=-5.5, D2Q9 stencil", "k", "o"),
        "G-5.0": ("G=-5.0", GREEN, "s"),
        "G-5.8": ("G=-5.8", RED, "^"),
        "stencil6": ("6th-order stencil", ORANGE, "D"),
        "stencil8": ("8th-order stencil", BLUE, "v"),
    }
    for var, (lab, col, mk) in styles.items():
        if var == "map1":
            g, lams_v, rts_v = g1, lams1, rts1
        else:
            g = group_means(
                [r for r in m23 if r["variant"] == var], lambda r: (r["lam"], r["rt"])
            )
            lams_v, rts_v = sorted({k[0] for k in g}), sorted({k[1] for k in g})
            z, lo, hi = zero_with_ci(g, lams_v, rts_v)
            numbers[var] = {"Lambda_star": z, "ci68": [lo, hi]}
        B = b_of_lambda(g, lams_v, rts_v)
        scale = np.max(np.abs(B))
        lp = pred[var]["Lambda_star"]
        sel = np.abs(np.array(lams_v) - lp) < 0.45
        ax.plot(
            np.array(lams_v)[sel] - lp,
            B[sel] / scale,
            "-",
            marker=mk,
            ms=3,
            color=col,
            label=lab.replace("G=", "$G=$"),
        )
    m3 = load(DATA / "map3d" / "map.jsonl")
    g3 = group_means(m3, lambda r: (r["lam"], r["rt"]), "c4R", "c4R_snap")
    lams3, rts3 = sorted({k[0] for k in g3}), sorted({k[1] for k in g3})
    B3 = b_of_lambda(g3, lams3, rts3)
    z, lo, hi = zero_with_ci(g3, lams3, rts3)
    numbers["sphere3d"] = {
        "Lambda_star": z,
        "ci68": [lo, hi],
        "B": dict(zip(map(str, lams3), B3.tolist())),
    }
    ax.plot(
        np.array(lams3) - 0.328,
        B3 / np.max(np.abs(B3)),
        "-",
        marker="*",
        ms=5,
        color="0.4",
        label=r"spheres, D3Q19",
    )
    ax.axhline(0, color="0.7", lw=0.5)
    ax.axvline(0, color="0.7", lw=0.5)
    ax.set_xlabel(r"$\Lambda-\Lambda^\ast_{\rm pred}$")
    ax.set_ylabel(r"$B/\max|B|$")
    ax.legend(fontsize=6, loc="upper left")
    ax.set_xlim(-0.42, 0.42)
    fig.savefig(FIGS / "collapse.pdf")
    plt.close(fig)

    # 3D raw: mean c4 R versus Lambda at the two radii
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    for rt, col in zip(rts3, (GREY, BLUE)):
        R = np.mean([np.mean([p[0] for p in g3[(lam, rt)]]) for lam in lams3])
        ax.plot(
            lams3,
            [np.mean([p[1] for p in g3[(lam, rt)]]) for lam in lams3],
            "o-",
            ms=3,
            color=col,
            label=rf"$R\approx{R:.0f}$",
        )
    ax.axvline(numbers["sphere3d"]["Lambda_star"], color=RED, lw=0.8, ls="--")
    ax.axvline(json.load(open(DATA / "closure" / "closure3d_full_summary.json"))["zero_pred"], color="k", lw=0.8, ls=":")  # flat interfaces
    ax.set_xlabel(r"$\Lambda$")
    ax.set_ylabel(r"mean $c_4R$")
    ax.legend(fontsize=7, loc="upper left")
    fig.savefig(FIGS / "spheres.pdf")
    plt.close(fig)

    numbers["predicted"] = {k: pred[k]["Lambda_star"] for k in pred}
    numbers["predicted_21"] = {"map1": 0.272, "G-5.0": 0.175, "G-5.8": 0.421}
    numbers["predicted_3d"] = {"110": 0.245, "210": 0.272, "111": 0.328}
    (DATA / "paper_numbers.json").write_text(
        json.dumps(numbers, indent=1, default=float)
    )
    for k, v in numbers.items():
        if isinstance(v, dict) and "Lambda_star" in v:
            print(
                f"{k}: Lambda* = {v['Lambda_star']:.3f} [{v['ci68'][0]:.3f}, {v['ci68'][1]:.3f}]"
            )


if __name__ == "__main__":
    main()
