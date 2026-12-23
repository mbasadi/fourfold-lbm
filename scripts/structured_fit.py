"""Item 1: re-fit the large drops with the structure of Eq. (mR). The fourfold flux obeys
    m = m4 + (m1_Gamma + alpha rho_l V(R))/R + alpha m_l/R + O(R^-2),
with alpha computed (not fitted). So y = m - alpha m_l/R = m4 + c/R; c is predicted as m1_Gamma + alpha rho_l V.
Also z = y - alpha rho_l V(R)/R (measured V) = m4 + m1_Gamma/R. Free parameters: two, like the plain linear fit.
-> data/closure/structured_fit.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
NU, SIG, RHO_L = 1 / 6, 0.0636, 2.2477
dm = {(t["Lambda"], t["Rt"]): t["pred_mean"] for t in json.load(open(D / "terrace_linear.json"))}  # offset term left in the means
fp = {round(x["Lambda"], 4): x for x in json.load(open(D / "feedback_predict.json"))}
ot = {round(x["Lambda"], 4): x for x in json.load(open(D / "outer_tangential.json"))}
out = []
for x in json.load(open(D / "gamma_check.json")):
    L4 = round(x["Lambda"], 4); f = fp[L4]; o = ot[L4]
    R = np.array(x["R"]); off = np.array([dm[x["Lambda"], r] for r in (20, 30, 40, 60)]); ml = np.array(x["m_l"]) - off; mv = np.array(x["m_v"]) - off; m = (ml + mv) / 2
    V = np.array(o["ut_l"]); al = f["alpha"]; m4c = -f["B_closure"] * SIG / NU
    lin = np.polyfit(1 / R, m, 1)
    y = m - al * ml / R; fy = np.polyfit(1 / R, y, 1)
    z = y - al * RHO_L * V / R; fz = np.polyfit(1 / R, z, 1)
    c_pred = f["m1_Gamma"] + al * RHO_L * o["ut_l_inf"]
    # with m4 fixed at the closure: one-parameter fits
    cz_fix = np.mean((z - m4c) * R)
    r = dict(Lambda=L4, alpha=al, m4_closure=m4c, m4_linear=lin[1], m1_linear=lin[0], m4_struct=fy[1], c_struct=fy[0], c_pred=c_pred,
             m4_z=fz[1], m1G_z=fz[0], m1G_pred=f["m1_Gamma"], m1G_z_fixed_m4=cz_fix, resid_z=float(np.abs(np.polyval(fz, 1 / R) - z).max()),
             resid_lin=float(np.abs(np.polyval(lin, 1 / R) - m).max()), z_R=((z - m4c) * R).tolist())
    out.append(r)
    print(f"Lambda {L4}: alpha {al:.2f}")
    print(f"   plain linear:   m4 {lin[1]*1e4:+.2f}e-4  m1 {lin[0]:+.4f}   (max resid {r['resid_lin']:.1e})")
    print(f"   structured y:   m4 {fy[1]*1e4:+.2f}e-4  c  {fy[0]:+.4f}   (pred m4 {m4c*1e4:+.2f}e-4, c {c_pred:+.4f})")
    print(f"   structured z:   m4 {fz[1]*1e4:+.2f}e-4  m1G {fz[0]:+.4f}  (pred {f['m1_Gamma']:+.4f}); max resid {r['resid_z']:.1e}")
    print(f"   m4 fixed at closure: R(z - m4) = {np.round((z - m4c) * R, 4)} -> mean {cz_fix:+.4f} vs m1G {f['m1_Gamma']:+.4f}")
json.dump(out, open(D / "structured_fit.json", "w"), indent=1)
