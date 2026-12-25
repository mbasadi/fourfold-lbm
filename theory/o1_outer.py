"""Item 4: close the order-one tangential flow of the drop. Outer mode-4 Stokes flow in both phases (liquid r^4, r^6;
vapour r^-4, r^-2) with the order-one interface conditions from flat steady states only:
   u_r,l = m4/rho_l,  u_r,v = m4/rho_v           (closure flux, same mass flux on both sides at O(1))
   u_t,v - u_t,l = s4                              (intrinsic slip of zero-shear flat states, sin 4theta amplitude)
   R (Sigma_rt,v - Sigma_rt,l) = 4 T4              (exact layer condition at O(1); T4 = cos 4theta amplitude of the tension)
Output: liquid and vapour tangential velocities and R*shear stresses at r = R, against the drops (outer_tangential.json).
Usage: o1_outer.py -> data/closure/o1_outer.json"""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from interface_stress import BASIS
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/closure"
NU, RHO_L = 1 / 6, 2.2477
g = np.linspace(0, np.pi / 4, 4001)
def _ext(th, v, sign):
    """Cubic spline through v(th) and its images under theta -> -theta and theta -> pi/2 - theta (period pi/2)."""
    t = np.concatenate([-th, th])
    w = np.concatenate([sign * v, v])
    o = np.argsort(t)
    t, w = t[o], w[o]
    return CubicSpline(np.append(t, t[0] + np.pi / 2), np.append(w, w[0]), bc_type="periodic")(g - np.pi / 2 * (g > t[-1]) * (g - np.pi / 2 >= t[0]))


def ext_even(th, v):  # symmetric about 0 and pi/4 (cos 4theta-type quantities)
    return _ext(np.asarray(th), np.asarray(v), 1)


def ext_odd(th, v):  # odd about 0 and pi/4 (sin 4theta-type quantities)
    return _ext(np.asarray(th), np.asarray(v), -1)


amp_c = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
amp_s = lambda f: 2 * np.trapezoid(f * np.sin(4 * g), g) / (np.pi / 4)  # noqa: E731
def solve(m4, s4, T4, rho_v, R=1.0):
    mul, muv = RHO_L * NU, rho_v * NU
    Lp, Vp = (4, 6), (-4, -2)
    row = lambda which, pw, mu: [BASIS[k][which](R, mu) for k in pw]  # noqa: E731
    M = np.zeros((4, 4)); b = np.zeros(4)
    M[0, :2] = row(0, Lp, mul); b[0] = m4 / RHO_L
    M[1, 2:] = row(0, Vp, muv); b[1] = m4 / rho_v
    M[2, :2] = [-x for x in row(1, Lp, mul)]; M[2, 2:] = row(1, Vp, muv); b[2] = s4
    M[3, :2] = [-R * x for x in row(4, Lp, mul)]; M[3, 2:] = [R * x for x in row(4, Vp, muv)]; b[3] = 4 * T4
    c = np.linalg.solve(M, b)
    V = lambda cc, pw, mu: sum(ci * BASIS[k][1](R, mu) for ci, k in zip(cc, pw))  # noqa: E731
    S = lambda cc, pw, mu: R * sum(ci * BASIS[k][4](R, mu) for ci, k in zip(cc, pw))  # noqa: E731
    return dict(V_l=V(c[:2], Lp, mul), V_v=V(c[2:], Vp, muv), RS_l=S(c[:2], Lp, mul), RS_v=S(c[2:], Vp, muv))
if __name__ == "__main__":
    ot = {round(x["Lambda"], 4): x for x in json.load(open(D / "outer_tangential.json"))}
    out = []
    for lam in (0.125, 0.1667, 0.25, 0.35):
        L4 = round(lam, 4); f = D / f"slip_check_{lam}.json"
        if not f.exists():
            print(f"Lambda {lam}: no slip data yet"); continue
        S = json.load(open(f)); th = np.array([x["theta"] for x in S])
        s4 = amp_s(ext_odd(th, np.array([x["slip"] for x in S])))
        rho_v = np.mean([x["rho_v"] for x in S])
        CM = json.load(open(D / f"cmoment_{lam}.json"))["rows"]; thc = np.array([x["theta"] for x in CM])
        T4 = amp_c(ext_even(thc, np.array([x["sigma"] for x in CM]))); T4s = amp_c(ext_even(thc, np.array([x["sigma_static"] for x in CM])))
        m4 = json.load(open(D / f"curved_{lam}.json"))["m4_O1"]
        o = ot[L4]
        r = solve(m4, s4, T4, rho_v); rs = solve(m4, s4, T4s, rho_v)
        meas = dict(V_l=o["ut_l_inf"], V_v=o["ut_v_inf"], RS_l=o["Rsrt_l_inf"], RS_v=o["Rsrt_v_inf"])
        T4_drop = (o["Rsrt_v_inf"] - o["Rsrt_l_inf"]) / 4
        out.append(dict(Lambda=L4, s4=s4, T4=T4, T4_static=T4s, T4_drop=T4_drop, m4=m4, pred=r, pred_static_T=rs, drop=meas))
        print(f"Lambda {lam}: inputs slip s4 {s4:+.5f} (drop {o['ut_v_inf'] - o['ut_l_inf']:+.5f}), T4 {T4:+.5f} (static {T4s:+.5f}; drop-implied {T4_drop:+.5f}), m4 {m4:+.2e}")
        for k in ("V_l", "V_v", "RS_l", "RS_v"):
            print(f"     {k:5s} predicted {r[k]:+.5f} (static T4 {rs[k]:+.5f})   drop {meas[k]:+.5f}")
    json.dump(out, open(D / "o1_outer.json", "w"), indent=1)
