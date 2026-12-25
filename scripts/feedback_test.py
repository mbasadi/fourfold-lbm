"""Test of the order-1/R flux relation on the node-held drops (G = -5.5, tau+ = 2, fluxes and velocities at nu = 1/6):
X(R) = R (m - m4) - [m1_Gamma + alpha (rho_l V + m_l) + beta a4], with m, m_l, a4 and the liquid velocity V measured at
each radius and the coefficients of closed_summary.json, must vanish as 1/R -> 0. Third-degree fit in 1/R through
R = 20-140; truncation: change when R = 20 is left out. The lattice-offset term is removed from m, m_l, a4.
-> data/closure/feedback_test.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from symmetric_drops import NU, RADII, SIG, closure, corrected  # noqa: E402

D, RL = ROOT / "data/closure", 2.2477
runs = json.load(open(D / "symmetric_drops.json"))["runs"]
out = []
for c in json.load(open(D / "closed_summary.json")):
    lam = c["Lambda"]
    m4 = closure(-5.5, lam)[0]
    Rs, X, Xn = [], [], []
    for t in RADII:
        rr = [r for r in runs if (r["taup"], r["G"], r["Lambda"], r["Rt"]) == (2.0, -5.5, lam, t) and r["k"] < 4]
        v = []
        for r in rr:
            R, _, m, _, a4, _ = corrected(r)  # a4 of the equimolar surface
            ml = r["m_l"] + m - (r["m_l"] + r["m_v"]) / 2
            x = R * (m - m4) - c["m1_Gamma"] - c["alpha"] * (RL * r["V"] + ml)
            v.append((R, x - c["beta"] * a4, x))
        a = np.mean(v, 0)
        Rs.append(a[0]); X.append(a[1]); Xn.append(a[2])
    x = 1 / np.array(Rs)
    P, P2 = np.linalg.pinv(np.vander(x, 4, increasing=True))[0], np.linalg.pinv(np.vander(x[1:], 4, increasing=True))[0]
    dm = NU and closure(-5.5, lam)[1] * SIG[-5.5] / NU           # uncertainty of m4
    sens = float(P @ np.array(Rs) + c["alpha"])
    out.append(dict(Lambda=lam, with_beta=float(P @ X), without_beta=float(P @ Xn), trunc=float(P2 @ np.array(X)[1:] - P @ X), dm4=float(sens * dm)))
    print(f"Lambda {lam}: limit with beta {P @ X:+.4f} (truncation {out[-1]['trunc']:+.4f}, m4 {abs(out[-1]['dm4']):.4f}), without {P @ Xn:+.4f}; X(R) {np.round(X, 4)}")
json.dump(out, open(D / "feedback_test.json", "w"), indent=1)

# Eq. (S5) without terms of order R^-2 as a prediction at finite radius: the effective A of a linear fit of a4 R over R = 20-60
print("effective A of linear fits, R = 20-60: Eq. (mR) alone, drops (slow flow)")
fits = {f["Lambda"]: f for f in json.load(open(D / "symmetric_drops.json"))["fits"] if (f["G"], f["set"]) == (-5.5, "slow")}
for c in json.load(open(D / "closed_summary.json")):
    o = json.load(open(D / f"curved_closed_{c['Lambda']}.json"))
    m4, s, y = o["m4"], SIG[-5.5], []
    R4 = np.array(fits[c["Lambda"]]["R"][:4])
    for R in R4:  # m and a4 solve two linear equations
        M = np.array([[1 - c["alpha"] / R, -c["beta"] / R], [NU / s, 1]])
        y.append(R * np.linalg.solve(M, [m4 + (c["m1_Gamma"] + c["alpha"] * RL * c["V0"]) / R, (c["A_layer"] + c["d4"]) / R])[1])
    print(f"{c['Lambda']:.4f} {np.polyfit(R4, y, 1)[1]:+.4f} {np.polyfit(R4, fits[c['Lambda']]['a4R'][:4], 1)[1]:+.4f}")
