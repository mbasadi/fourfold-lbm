"""Step 1b: which pressure drives the 1/R flux? Add a uniform mass source in the liquid or the vapour bulk
next to interface 1 (3-20 lu), solve the inner problem at zero average flux, and compare the change of the
zero-flux EOS vapour pressure with the viscous normal stress 2 nu q dJ_n/dn the source creates on that side."""
import json
import numpy as np
import curved
NU = 1 / 6
lam = 0.25; q = 2 * lam
S = json.load(open(f"../data/closure/curved_{lam}.json"))
x = min(S["rows"], key=lambda r: abs(np.degrees(r["theta"]) - 13))
ot = {round(o["Lambda"], 4): o for o in json.load(open("../data/closure/outer_tangential.json"))}[0.25]
U4, S4 = ot["ut_l_inf"], ot["Rsrt_l_inf"]
th = x["theta"]
cv = curved.Curved(th, lam, q=q)
cv.family2(Jn0=x["Jhat"], Ufun=lambda t: U4 * np.sin(4 * t))
rl = cv.plateau_l(cv.fs, cv.r0)
cv.shear_slope_l = S4 * np.sin(4 * th) / (rl * NU) + U4 * np.sin(4 * th)
base_src = cv.source()
n = cv.fs.n
zz = ((cv.fs.z - cv.z0) + cv.L / 2) % cv.L - cv.L / 2
o0 = None
for side, s in ((None, 0.0), ("l", 2e-3), ("v", 2e-3), ("v", -2e-3)):
    C = base_src.copy()
    if side:
        sel = (zz < 0) & (zz > -20) if side == "l" else (zz > 0) & (zz < 20)
        C[:n] -= s * sel  # residual rows = -source: inject mass s per unit length (per unit kappa)
    cv.source = lambda C=C: C
    o = cv.solve()
    tau_l = 2 * NU * q * o["dJn_slope_l"]
    tau_v = 2 * NU * q * o["dJn_slope_v"]
    if o0 is None:
        o0 = dict(o, tau_l=tau_l, tau_v=tau_v)
        print(f"base: dp_v {o['dp_v']:+.5f} Gamma {o['d_rho_l']:.5f} tau_l {tau_l:+.5f} tau_v {tau_v:+.5f}", flush=True)
        continue
    print(f"source {side} {s:+.0e}: d(dp_v) {o['dp_v'] - o0['dp_v']:+.5f}  d(c_l^2 Gamma) {0.16 * (o['d_rho_l'] - o0['d_rho_l']):+.5f}  "
          f"d tau_l {tau_l - o0['tau_l']:+.5f}  d tau_v {tau_v - o0['tau_v']:+.5f}", flush=True)
