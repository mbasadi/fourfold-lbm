"""Rows of the tables of large drops and of zeros (node-held drops, slow flow) and the numbers quoted in the text, from
data/closure/symmetric_drops.json (scripts/symmetric_drops.py). Prints LaTeX. Usage: table_models.py"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "data/closure"
F, NU = json.load(open(D / "symmetric_drops.json"))["fits"], 1 / 6
QD = json.load(open(D / "closure2_quadrature.json"))
CASES = ((-5.5, (0.125, 0.1667, 0.25, 0.35)), (-5.0, (0.125, 0.1667, 0.25)), (-5.8, (0.1667, 0.25, 0.35, 0.5)))
NAME = {0.125: "$1/8$", 0.1667: "$1/6$", 0.25: "$1/4$", 0.35: "$0.35$", 0.5: "$0.5$"}


def get(G, lam, name):
    return [f for f in F if f["G"] == G and f["set"] == name and abs(f["Lambda"] - lam) < 1e-3][0]


def num(x, e):
    """value(error) in units of 1e-4, one decimal (two if the error is below 0.1)."""
    x, e = x * 1e4, e * 1e4
    if e < 0.095:
        return f"${x:.2f}({max(1, round(e * 100))})$".replace("$-0.00(", "$0.00(")
    return (f"${x:.1f}({e:.1f})$" if e >= 0.95 else f"${x:.1f}({round(e * 10)})$").replace("$-0.0(", "$0.0(")


if __name__ == "__main__":
    sl, rows = [], []
    for G, Ls in CASES:
        rows.append(r"\multicolumn{11}{l}{$G=%.1f$}\\" % G)
        for lam in Ls:
            c = get(G, lam, "slow")
            sl.append(c)
            p = c["B_flux_pred"]
            rows.append(" & ".join([NAME[lam], num(c["B_cub"], c["B_tot"])] + [f"${abs(c[k]) * 1e4:.2f}$" for k in ("B_samp", "B_trunc", "B_box")] +
                                   [num(p, c["dB_flux"]), f"${(c['B_cub'] - p) * 1e4:+.1f}$", num(c["m0_cub"], c["m0_tot"]), num(c["m0_pred"], c["dB_flux"] * c["sigma"] / NU),
                                    num(c["res_cub"], c["res_tot"]), f"${c['B_quad'] * 1e4:.1f}$"]) + r"\\")
    print("\n".join(rows))
    a = lambda k: np.array([c[k] for c in sl])  # noqa: E731
    B, P, m, q = a("B_cub"), a("B_flux_pred"), a("m0_cub"), a("m0_pred")
    tot = np.hypot(a("B_tot"), a("dB_flux"))
    dm = np.hypot(a("m0_tot"), a("dB_flux") * a("sigma") / NU)
    r1 = lambda v: np.round(v, 2)  # noqa: E731
    print("\nB - P", r1((B - P) * 1e4), "\n  over total error", r1((B - P) / tot), "mean", r1(((B - P) * 1e4).mean()), "chi2", r1((((B - P) / tot) ** 2).sum()))
    print("fit B on P: slope, offset", np.polyfit(P, B, 1) * [1, 1e4], "weighted", np.polyfit(P, B, 1, w=1 / tot) * [1, 1e4])
    print("m - q", r1((m - q) * 1e4), "\n  over total error", r1((m - q) / dm), "\ndelta", r1(a("res_cub") * 1e4), "over", r1(a("res_cub") / a("res_tot")))
    print("signed trunc B", r1(a("B_trunc") * 1e4), "m", r1(a("m0_trunc") * 1e4))
    print("B_tot", r1(a("B_tot") * 1e4), "m_tot", r1(a("m0_tot") * 1e4), "res_tot", r1(a("res_tot") * 1e4))
    y = np.array([c["B_at140"] for c in sl]) * 1e4
    print("a4(140) - cubic from 20-90", r1(y[:, 0] - y[:, 1]), "\na4(140) - quadratic from 20-60", r1(y[:, 0] - y[:, 2]))
    print("second degree 20-60 minus P", r1((a("B_quad") - P) * 1e4), "\nlinear 20-60 minus cubic", r1((a("B_lin") - B) * 1e4))
    print("u2 at tau+ = 1", {(c["G"], c["Lambda"]): r1(np.array(c["u2_at_tau1"])[:, 0] * 1e4).tolist() for c in sl})
    x = 1 / np.array(sl[0]["R"])
    W = np.linalg.pinv(np.vander(x, 4, increasing=True))[0]
    print("weights of the intercept", r1(W), "boxes 6R", r1(W[4:].sum()))

    def cross(L, y):  # linear in ln(Lambda) between the two neighboring values
        i = np.where(np.diff(np.sign(y)))[0][0]
        return float(L[i] * (L[i + 1] / L[i]) ** (-y[i] / (y[i + 1] - y[i])))

    rng = np.random.default_rng(0)
    for G, Ls in CASES:
        L, qd = np.array(Ls), QD[f"G{G}"]
        pred = cross(np.array([r["Lambda"] for r in qd]), np.array([r["B"]["spline"] for r in qd]))
        b, e = np.array([get(G, x, "slow")["B_cub"] for x in Ls]), np.array([get(G, x, "slow")["B_tot"] for x in Ls])
        z = np.std([cross(L, b + e * rng.normal(size=len(b))) for _ in range(4000)])
        other = {f"{s} {k}": round(cross(L, np.array([get(G, x, s)[k] for x in Ls])), 3) for s, k in (("tau1", "B_lin"), ("tau1", "B_quad"), ("slow", "B_lin"), ("slow", "B_quad"), ("slow", "B_cub90"), ("slow", "B_cub30"))}
        print(f"zero G {G}: prediction {pred:.4f}, drops {cross(L, b):.4f} +- {z:.4f}", other)
    for v in ("stencil6", "stencil8"):
        print(v, round(cross(np.array([r["Lambda"] for r in QD[v]]), np.array([r["B"]["spline"] for r in QD[v]])), 4))
