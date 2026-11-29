"""Predictions for bubbles (vapour inside, liquid outside), from the same flat-state and inner-problem data as drops.
Inversion symmetry of the lattice maps the flat state of normal n onto that of -n with u -> -u, so for a bubble
(outward normal = vapour -> liquid): m4_b = -m4_d, slip_b = -s4, Z_b = -Z_d, tension unchanged.
O(1): B_b = -nu m4_b/sigma = -B_d (identity a4 = -nu m/sigma - Z4/(sigma R) holds for bubbles: bubble_identity.py).
Liquid outside: R p4,l = 6 nu (m_l - rho_l V) (vs -10 nu (m_l + rho_l V) inside), so the feedback coefficient is
alpha_b = 0.6 alpha and m_b1 = m1_Gamma + 0.6 alpha (m_b,l - rho_l V_b), with m1_Gamma the same as for drops
(curvature flips sign together with the outward normal). V_b from the order-one outer flow with the phases swapped.
-> data/closure/bubble_predict.json"""
import json
from pathlib import Path
import numpy as np
from interface_stress import BASIS
D = Path(__file__).resolve().parents[1] / "data/closure"
NU, SIG, RHO_L = 1 / 6, 0.059, 2.2477
def o1(m4, s4, T4, rho_v, inner_rho, outer_rho, R=1.0):
    """interior phase density inner_rho (powers 4,6), exterior outer_rho (powers -4,-2); slip = u_t,v - u_t,l;
    tangential layer condition R(S_rt,ext - S_rt,int) = 4 T4. Returns u_t of the liquid at r = R."""
    mui, mue = inner_rho * NU, outer_rho * NU; Ip, Ep = (4, 6), (-4, -2)
    row = lambda w, pw, mu: [BASIS[k][w](R, mu) for k in pw]  # noqa: E731
    M = np.zeros((4, 4)); b = np.zeros(4)
    M[0, :2] = row(0, Ip, mui); b[0] = m4 / inner_rho
    M[1, 2:] = row(0, Ep, mue); b[1] = m4 / outer_rho
    vi, ve = row(1, Ip, mui), row(1, Ep, mue)
    if inner_rho < outer_rho:   # bubble: vapour inside
        M[2, :2] = vi; M[2, 2:] = [-x for x in ve]
    else:                       # drop: liquid inside
        M[2, :2] = [-x for x in vi]; M[2, 2:] = ve
    b[2] = s4
    M[3, :2] = [-x for x in row(4, Ip, mui)]; M[3, 2:] = row(4, Ep, mue); b[3] = 4 * T4
    c = np.linalg.solve(M, b)
    Vi = sum(ci * BASIS[k][1](R, mui) for ci, k in zip(c[:2], Ip)); Ve = sum(ci * BASIS[k][1](R, mue) for ci, k in zip(c[2:], Ep))
    return Ve if inner_rho < outer_rho else Vi
fp = {round(x["Lambda"], 4): x for x in json.load(open(D / "feedback_predict.json"))}
O1 = {round(x["Lambda"], 4): x for x in json.load(open(D / "o1_outer.json"))}
out = []
for L4 in sorted(fp):
    f, o = fp[L4], O1[L4]
    m4d = -f["B_closure"] * SIG / NU; al = f["alpha"]; m1G = f["m1_Gamma"]
    layer_d = f["A_asym"] + NU * f["m1_asym"] / SIG          # -Z4_d/sigma
    rv = 0.0566
    Vd = o1(m4d, o["s4"], o["T4"], rv, RHO_L, rv)
    Vb = o1(-m4d, -o["s4"], o["T4"], rv, rv, RHO_L)
    Bb = -NU * (-m4d) / SIG
    m1b = m1G + 0.6 * al * (-m4d - RHO_L * Vb)
    Ab = -NU * m1b / SIG - layer_d
    m1d = m1G + al * (m4d + RHO_L * Vd)
    Ad = -NU * m1d / SIG + layer_d
    Rs = np.array([20.0, 30.0, 40.0, 60.0])
    mb = (-m4d + m1G / Rs - 0.6 * al * RHO_L * Vb / Rs) / (1 - 0.6 * al / Rs)
    a4Rb = -NU * Rs * mb / SIG - layer_d                     # a4 R = -nu R m/sigma - Z4_b/sigma, Z4_b = -Z4_d -> -Z4_b/sigma = -layer_d
    md = (m4d + m1G / Rs + al * RHO_L * Vd / Rs) / (1 - al / Rs)
    a4Rd = -NU * Rs * md / SIG + layer_d
    r = dict(Lambda=L4, B_drop=-NU * m4d / SIG, B_bubble=Bb, V_drop=Vd, V_bubble=Vb, alpha_bubble=0.6 * al, A_inf_drop=Ad, A_inf_bubble=Ab,
             R=Rs.tolist(), a4R_bubble=a4Rb.tolist(), a4R_drop=a4Rd.tolist())
    out.append(r)
    print(f"Lambda {L4}: B drop {r['B_drop']*1e4:+.1f}e-4 -> bubble {Bb*1e4:+.1f}e-4; V_l drop {Vd:+.5f}, bubble {Vb:+.5f}; "
          f"A_inf drop {Ad:+.4f}, bubble {Ab:+.4f}; a4R bubble at R 20/30/40/60 {np.round(a4Rb, 4)} (drop {np.round(a4Rd, 4)})")
json.dump(out, open(D / "bubble_predict.json", "w"), indent=1)
