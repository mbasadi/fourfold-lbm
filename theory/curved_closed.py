"""First-order curved inner problem closed on flat interfaces only: no input from the drops.
For one Lambda, in the limit of slow flow (viscosity x SLOW at fixed Lambda, velocities scaled back to tau+ = 1):
  1. rho*(theta), K(theta) of continuous flat interfaces and the closure flux J(theta) (theory/cflat.py);
  2. the shear-free family carrying J (CFanSlab3: both bulks shear-free), its slip s4, tension T4 and layer moment Z4;
  3. the order-one outer flow (theory/o1_outer.py): liquid velocity V0 and liquid shear at r = R;
  4. the curvature response Gamma(theta) with that velocity and shear (theory/curved.py);
  5. m1_Gamma, alpha, m1 = m1_Gamma + alpha (rho_l V0 + m4), A_inf = -nu m1/sigma - Z4/sigma.
Also dm1_Gamma/dV0 by a finite difference (same family, V0 changed). Usage: curved_closed.py LAMBDA [h] [nosens]
-> data/closure/curved_closed_<LAMBDA>[_h<h>].json"""
import json
import sys
from pathlib import Path

import numpy as np

import cflat
import cmoment
import curved
from o1_outer import amp_c, amp_s, ext_even, ext_odd, solve as outer

ROOT = Path(__file__).resolve().parents[1]
SLOW, NU, SIG, RHO_L = 30.0, 1 / 6, 0.0636, 2.2477
THETAS = np.radians([5, 9, 13, 17, 21, 25, 29, 33, 37, 41]) + 0.00123
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731


def kin(K, f):
    v = K * f
    return amp_c(v - avg(v) / avg(K) * K)


if __name__ == "__main__":
    lam = float(sys.argv[1])
    h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    sens = "nosens" not in sys.argv
    q1, q = 2 * lam, 2 * lam / SLOW            # q at tau+ = 1 and in the slow run
    S = json.load(open(ROOT / f"data/closure/curved_{lam}.json"))
    th = THETAS
    kd = [cflat.kinetic(t, lam, q=q, Jn=2e-4) for t in th]
    K, rs = ext_even(th, np.array([o["K"] for o in kd])), ext_even(th, np.array([o["rho_star"] for o in kd]))
    rl0 = avg(K * rs) / avg(K)
    Jh = np.array([o["K"] * (rl0 - o["rho_star"]) for o in kd])
    m4 = q1 * amp_c(ext_even(th, Jh))
    V0, RS, res = 0.0, 0.0, {}
    for it in range(2):  # the slip and tension hardly depend on V0: two passes
        sl, sg, M, rv = [], [], [], []
        for t, J in zip(th, Jh):
            cv = curved.Curved(t, lam, q=q, h=h); cv.fam3 = True
            fs, r, JJ, err = cv.member2(t, Jn0=J, Ul=V0 * np.sin(4 * t) / SLOW)
            z1 = cv.ze1(fs, r); ut = fs.th @ (q * JJ / r) * SLOW
            zz = ((fs.z - z1) + cv.L / 2) % cv.L - cv.L / 2
            sl.append(ut[(zz > 10) & (zz < 16)].mean() - ut[(zz > -16) & (zz < -10)].mean()); rv.append(r[(zz > 10) & (zz < 16)].mean())
            mo = cmoment.moment(fs, r, JJ, taup=0.5 + lam / q)  # the populations need the tau+ of the slow run
            sg.append(mo["sigma"]); M.append(mo["M"])
        s4, T4 = amp_s(ext_odd(th, np.array(sl))), amp_c(ext_even(th, np.array(sg)))
        o = outer(m4, s4, T4, np.mean(rv))
        V0, RS = o["V_l"], o["RS_l"]
    Z4 = amp_c(ext_even(th, np.array(M)))
    print(f"Lambda {lam} h {h}: m4 {m4:+.3e} s4 {s4:+.5f} T4 {T4:+.5f} V0 {V0:+.5f} R Sigma_rt,l {RS:+.6f} Z4/sigma {Z4 / SIG:+.4f}", flush=True)

    def response(V):
        rows = []
        for t, J in zip(th, Jh):
            cv = curved.Curved(t, lam, q=q, h=h); cv.fam3 = True
            cv.family2(Jn0=J, Ufun=lambda x: V * np.sin(4 * x) / SLOW)
            rl = cv.plateau_l(cv.fs, cv.r0)
            cv.shear_slope_l = (RS * np.sin(4 * t) / (rl * NU) + V * np.sin(4 * t)) / SLOW
            o = cv.solve()
            rows.append(dict(theta=float(t), Gamma=o["d_rho_l"], dp_v=o["dp_v"], dJ_l=o["dJn_l"], dJ_v=o["dJn_v"], laplace=o["laplace"], resid=o["lin_resid"], family_err=float(cv.family_err)))
            print(f"   V {V:+.5f} theta {np.degrees(t):5.1f}: Gamma {o['d_rho_l']:.4f} dJ_l {o['dJn_l']:+.4f} dJ_v {o['dJn_v']:+.4f} resid {o['lin_resid']:.0e}", flush=True)
        Gm = ext_even(th, np.array([x["Gamma"] for x in rows]))
        return rows, q1 * kin(K, -Gm)

    rows, m1G = response(V0)
    G5 = -5.5
    cl2 = 1 / 3 + G5 / 3 * (1 - np.exp(-RHO_L)) * np.exp(-RHO_L)
    alpha = q1 * kin(K, np.cos(4 * g)) * (-10 * NU / cl2)
    m1 = m1G + alpha * (RHO_L * V0 + m4)
    A = -NU * m1 / SIG - Z4 / SIG
    out = dict(Lambda=lam, h=h, m4=m4, B=-NU * m4 / SIG, s4=s4, T4=T4, V0=V0, RS_l=RS, Z4=Z4, m1_Gamma=m1G, alpha=alpha, m1=m1, A_flux=-NU * m1 / SIG, A_layer=-Z4 / SIG, A_inf=A,
               K=[o["K"] for o in kd], rho_star=[o["rho_star"] for o in kd], J=Jh.tolist(), slip=sl, sigma=sg, M=M, rows=rows)
    if sens:
        _, m1Gb = response(V0 + 1e-3)
        out["dm1G_dV0"] = (m1Gb - m1G) / 1e-3
        out["dA_dV0"] = -NU / SIG * (out["dm1G_dV0"] + alpha * RHO_L)
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items() if not isinstance(v, list)})
    tag = "" if h == 0.25 else f"_h{h:g}"
    json.dump(out, open(ROOT / f"data/closure/curved_closed_{lam}{tag}.json", "w"), indent=1)
