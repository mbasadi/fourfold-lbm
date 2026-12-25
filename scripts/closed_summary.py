"""Displacement at order 1/R from flat interfaces and the curved inner problem alone (theory/curved_closed.py):
    m1 = q [K (rho_l1 + zeta cos 4theta - (1 + 15 B cos 4theta) Gamma)]_4 = m1_Gamma + alpha (rho_l V0 + m4) + beta B,
    A_inf = -nu m1/sigma - Z4/sigma.
It is compared with the equimolar surface of the drops, measured from the density moment. The iso-density contour used elsewhere
adds d4/R to a4; d4 from flat interfaces (theory/contour_offset.py) is compared with the difference of the two shapes.
The factor 1 + 15 B cos 4theta is the local curvature (times R) of the interface r = R (1 + B cos 4theta). The same relation is
also evaluated with the vapor pressure, and both are compared with the 1/R coefficient of the node-held drops with B fixed
(third degree in 1/R through R = 20-140; without R = 20 as a truncation test). Rows of Table "tab:inner"
(LaTeX), grid refinement. -> data/closure/closed_summary.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/closure"
sys.path.insert(0, str(ROOT / "theory"))
from o1_outer import amp_c, ext_even, g, solve as outer  # noqa: E402

NU, SIG, RL = 1 / 6, 0.0636, 2.2477
CL2 = 1 / 3 - 5.5 / 3 * (1 - np.exp(-RL)) * np.exp(-RL)
RV = np.mean([x["rho_v"] for x in json.load(open(D / "slip_check_0.25.json"))])
C4 = np.cos(4 * g)
D4 = {x["Lambda"]: x["d4"] for x in json.load(open(D / "contour_offset.json"))}
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731


def kin(K, f):
    v = K * f
    return amp_c(v - avg(v) / avg(K) * K)


def order1(o):
    """m1 and A_inf from the liquid density and from the vapor pressure, for one output of curved_closed.py."""
    q = 2 * o["Lambda"]
    ex = lambda v: ext_even(np.array([r["theta"] for r in o["rows"]]), np.array(v))  # noqa: E731
    K, Gm, pv = ex(o["K"]), ex([r["Gamma"] for r in o["rows"]]), ex([r["dp_v"] for r in o["rows"]]) / CL2
    beta, beta_v = -15 * q * kin(K, Gm * C4), -15 * q * kin(K, pv * C4)
    # vapor: R p_{4,v} = 6 mu_v (U_v - V_v) with U_v = m4/rho_v
    Vv = outer(o["m4"], o["s4"], o["T4"], RV)["V_v"]
    m1 = o["m1"] + beta * o["B"]
    m1v = q * kin(K, 6 * NU * (o["m4"] - RV * Vv) * C4 / CL2 - pv) + beta_v * o["B"]
    A = lambda m: float(-NU * m / SIG + o["A_layer"])  # noqa: E731
    return dict(beta=float(beta), m1=float(m1), A_flux=float(-NU * m1 / SIG), A_inf=A(m1), m1_vapor=float(m1v), A_inf_vapor=A(m1v), A_inf_uniform_curvature=A(o["m1"]))


def drops(lam):
    """1/R coefficient of a4 on the node-held drops: B free (third degree, total error), and B fixed at its prediction."""
    f = [f for f in json.load(open(D / "symmetric_drops.json"))["fits"] if (f["G"], f["Lambda"], f["set"]) == (-5.5, lam, "slow")][0]
    R = np.array(f["R"])
    x = 1 / R
    y, e = np.array(f["aeqR"]) * x - f["B_flux_pred"], np.array(f["Beq_se_pts"])
    P = np.linalg.pinv(np.column_stack([x, x**2, x**3]))
    P2 = np.linalg.pinv(np.column_stack([x, x**2, x**3])[1:])
    trunc = float(P2[0] @ y[1:] - P[0] @ y)
    err = np.sqrt((P[0] ** 2 * e**2).sum() + (P[0].sum() * f["dB_flux"]) ** 2 + trunc**2 + (0.10e-4 * P[0][R > 80].sum()) ** 2)
    return dict(A_free=f["Beq_cub_slope"], A_free_tot=f["Beq_tot_slope"], d4_drops=f["B_cub_slope"] - f["Beq_cub_slope"], d4_drops_trunc=f["B_trunc_slope"] - f["Beq_trunc_slope"], A_drops=float(P[0] @ y), A_drops_tot=float(err), A_drops_trunc=trunc, dA_dB=float(-P[0].sum()), coef=(P @ y).tolist())


if __name__ == "__main__":
    out = []
    name = {0.125: "$1/8$ ", 0.1667: "$1/6$ ", 0.25: "$1/4$ ", 0.35: "$0.35$"}
    t = lambda v: f"${v * 1e3:.1f}$"  # noqa: E731
    for lam in name:
        o = json.load(open(D / f"curved_closed_{lam}.json"))
        a, d = order1(o), drops(lam)
        out.append(dict(Lambda=lam, **{k: o[k] for k in ("m4", "alpha", "m1_Gamma", "V0", "A_layer")}, **a, **d, d4=D4[lam]))
        print(" & ".join([name[lam], f"${o['alpha']:.2f}$", f"${a['beta']:.2f}$", t(o["m1_Gamma"]), t(o["V0"]), t(a["m1"]), t(a["A_flux"]), t(o["A_layer"]), t(a["A_inf"]), t(a["A_inf_vapor"]), 
                          f"${d['A_free'] * 1e3:.0f}({max(1, round(d['A_free_tot'] * 1e3))})$", f"${d['A_drops'] * 1e3:.0f}({max(1, round(d['A_drops_tot'] * 1e3))})$"]) + r"\\")
        print(f"      uniform curvature: {a['A_inf_uniform_curvature']:+.4f}; drops, B fixed: {d['A_drops']:+.4f} trunc {d['A_drops_trunc']:+.4f}, dA/dB {d['dA_dB']:.0f}, minus A_inf {d['A_drops'] - a['A_inf']:+.4f} ({d['A_drops_tot']:.4f}), B free {d['A_free'] - a['A_inf']:+.4f} ({d['A_free_tot']:.4f}), B shift that removes the difference {(d['A_drops'] - a['A_inf']) / -d['dA_dB'] * 1e4:+.2f}e-4; 0.71 B = {0.71 * o['B']:+.4f}; feedback alpha - beta nu/sigma = {o['alpha'] - a['beta'] * NU / SIG:.2f}, beta nu/sigma = {a['beta'] * NU / SIG:.2f}; dA/dV0 {o.get('dA_dV0')}")
    print("\nslopes in 1/R of the drops (third degree, total error) against flat interfaces: shape identity a_eq + nu m/sigma, flux part, and contour minus equimolar surface")
    for r in [f for f in json.load(open(D / "symmetric_drops.json"))["fits"] if (f["G"], f["set"]) == (-5.5, "slow")]:
        s = [x for x in out if x["Lambda"] == r["Lambda"]][0]
        print(f"{r['Lambda']:.4f} identity {r['res_cub_slope']:+.4f}({r['res_tot_slope']:.4f}) vs -Z4/sigma {s['A_layer']:+.4f}; flux {-NU / SIG * r['m0_cub_slope']:+.4f}({NU / SIG * r['m0_tot_slope']:.4f}) vs {s['A_flux']:+.4f}; d4 {s['d4_drops']:+.4f} (truncation {s['d4_drops_trunc']:+.4f}) vs {s['d4']:+.4f}")
    f = D / "curved_closed_0.25_h0.125.json"
    if f.exists():
        a, b = json.load(open(D / "curved_closed_0.25.json")), json.load(open(f))
        print("h 0.25 -> 0.125:", {k: (round(a[k], 5), round(b[k], 5)) for k in ("m4", "m1_Gamma", "V0", "alpha", "A_layer")}, "A_inf", order1(a)["A_inf"], order1(b)["A_inf"], "max |dGamma|", max(abs(p["Gamma"] - q["Gamma"]) for p, q in zip(a["rows"], b["rows"])))
    json.dump(out, open(D / "closed_summary.json", "w"), indent=1)
