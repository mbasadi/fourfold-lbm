"""Order-one tangential flow at finite R, without extrapolating the drops in 1/R.
(1) At each measured R: outer mode-4 Stokes flow in both phases with the drop's measured fluxes and measured slip
    (V_v - V_l from data/closure/slip_law_drops.json) and the flat-state tangential stress jump R[Sigma_rt] = 4 T4.
    Predicts V_l(R), V_v(R) and the shears, to compare with the drops at the same R.
(2) The slip extrapolated with its zero-shear flat value s4 fixed: slip = s4 + a/R + b/R^2 (vs free fits).
Usage: finiteR_tangential.py -> data/closure/finiteR_tangential.json"""
import json
from pathlib import Path
import numpy as np
from interface_stress import BASIS
D = Path(__file__).resolve().parents[1] / "data/closure"
NU, RHO_L, RHO_V = 1 / 6, 2.2477, 0.0563
def solve(R, m_l, m_v, slip, T4):
    mul, muv = RHO_L * NU, RHO_V * NU; Lp, Vp = (4, 6), (-4, -2)
    M = np.zeros((4, 4)); b = np.zeros(4)
    M[0, :2] = [BASIS[k][0](R, mul) for k in Lp]; b[0] = m_l / RHO_L
    M[1, 2:] = [BASIS[k][0](R, muv) for k in Vp]; b[1] = m_v / RHO_V
    M[2, :2] = [-BASIS[k][1](R, mul) for k in Lp]; M[2, 2:] = [BASIS[k][1](R, muv) for k in Vp]; b[2] = slip
    M[3, :2] = [-R * BASIS[k][4](R, mul) for k in Lp]; M[3, 2:] = [R * BASIS[k][4](R, muv) for k in Vp]; b[3] = 4 * T4
    c = np.linalg.solve(M, b)
    f = lambda w, cc, pw, mu: sum(ci * BASIS[k][w](R, mu) for ci, k in zip(cc, pw))  # noqa: E731
    return f(1, c[:2], Lp, mul), f(1, c[2:], Vp, muv), R * f(4, c[:2], Lp, mul), R * f(4, c[2:], Vp, muv)
o1 = {round(x["Lambda"], 4): x for x in json.load(open(D / "o1_outer.json"))}
ot = {round(x["Lambda"], 4): x for x in json.load(open(D / "outer_tangential.json"))}
gc = {round(x["Lambda"], 4): x for x in json.load(open(D / "gamma_check.json"))}
sl = {round(x["Lambda"], 4): x for x in json.load(open(D / "slip_law_drops.json"))}
out = []
for lam in (0.125, 0.1667, 0.25, 0.35):
    L4 = round(lam, 4); o, t, g, s = o1[L4], ot[L4], gc[L4], sl[L4]
    R = np.array(s["R"]); slip = np.array(s["slip"]); x = 1 / R
    pr = np.array([solve(Ri, ml, mv, si, o["T4"]) for Ri, ml, mv, si in zip(R, g["m_l"], g["m_v"], slip)])
    Vl, Vv = np.array(t["ut_l"]), np.array(t["ut_v"])
    lin = np.polyfit(x, slip, 1); quad = np.polyfit(x, slip, 2)
    A = np.c_[x, x**2]; ab, *_ = np.linalg.lstsq(A, slip - o["s4"], rcond=None); rfix = np.abs(A @ ab - (slip - o["s4"])).max()
    # V_l along the s4-anchored slip law and measured flux trend, extrapolated: solve at large R
    Rbig = np.array([60, 120, 240, 480, 1e4])
    mlf, mvf = np.polyfit(x, g["m_l"], 1), np.polyfit(x, g["m_v"], 1)
    big = [solve(Rb, np.polyval(mlf, 1 / Rb), np.polyval(mvf, 1 / Rb), o["s4"] + ab[0] / Rb + ab[1] / Rb**2, o["T4"]) for Rb in Rbig]
    res = dict(Lambda=L4, R=R.tolist(), Vl_pred=pr[:, 0].tolist(), Vl_meas=Vl.tolist(), Vv_pred=pr[:, 1].tolist(), Vv_meas=Vv.tolist(),
               RSl_pred=pr[:, 2].tolist(), RSl_meas=t["Rsrt_l"], RSv_pred=pr[:, 3].tolist(), RSv_meas=t["Rsrt_v"],
               slip_lin_inf=lin[-1], slip_quad_inf=quad[-1], s4=o["s4"], slip_fixed_ab=ab.tolist(), slip_fixed_maxres=rfix,
               Vl_lin_extrap_meas=np.polyfit(x, Vl, 1)[-1], Vl_quad_extrap_meas=np.polyfit(x, Vl, 2)[-1], Vl_O1=o["pred"]["V_l"],
               Vl_along_law=[b[0] for b in big], Rbig=Rbig.tolist())
    out.append(res)
    print(f"Lambda {lam}: R {np.round(R)}")
    print(f"   V_l (measured slip, T4 flat) {np.round(pr[:, 0] * 1e3, 3)}  drops {np.round(Vl * 1e3, 3)} e-3   ratio {np.round(pr[:, 0] / Vl, 3)}")
    print(f"   R S_l pred {np.round(pr[:, 2] * 1e3, 2)} drops {np.round(np.array(t['Rsrt_l']) * 1e3, 2)}; R S_v pred {np.round(pr[:, 3] * 1e3, 2)} drops {np.round(np.array(t['Rsrt_v']) * 1e3, 2)}")
    print(f"   slip -> R=inf: linear {lin[-1] * 1e3:+.2f}, quadratic {quad[-1] * 1e3:+.2f}, flat s4 {o['s4'] * 1e3:+.2f} (s4-anchored a/R+b/R^2 max resid {rfix * 1e3:.2f}e-3)")
    print(f"   V_l -> inf: drops linear {res['Vl_lin_extrap_meas'] * 1e3:+.3f}, quadratic {res['Vl_quad_extrap_meas'] * 1e3:+.3f}; along s4-anchored law at R {Rbig.astype(int)}: "
          f"{np.round(np.array(res['Vl_along_law']) * 1e3, 3)}; O(1) theory {o['pred']['V_l'] * 1e3:+.3f}")
json.dump(out, open(D / "finiteR_tangential.json", "w"), indent=1)
