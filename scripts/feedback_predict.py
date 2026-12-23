"""Self-consistent O(1/R) prediction with the liquid-pressure feedback.
The liquid's Stokes pressure at r = R is R P4_l = -10 mu_l (U + V) (U = m_l/rho_l, V = u_t,l: liquid velocity at the
interface), so the fourfold liquid-density drive R P4_l/c_l^2 contains the flux itself. With the inner kinetic relation:
  m(R) = m0 + {m1_Gamma + q[K D(R) cos4t]_4}/R,  D(R) = -10 nu (rho_l V + m_l(R))/c_l^2,  m_l = m + s_l/R,
solved for m(R) (linear). Inputs: inner (curved_*.json m0, curved2_*.json K, Gamma, dJ_l), O(1) liquid velocity
V0 (outer_tangential.json), Z4 (cmoment_*.json). No drop data at O(1/R).
Output: a4 R = -nu R m/sigma - Z4/sigma vs the drops (bigbox2_corrected.json, lattice-offset term removed). -> data/closure/feedback_predict.json"""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/closure"
NU, SIG, G, RHO_L = 1 / 6, 0.0636, -5.5, 2.2477
cl2 = 1 / 3 + G / 3 * (1 - np.exp(-RHO_L)) * np.exp(-RHO_L)
g = np.linspace(0, np.pi / 4, 4001)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def kin(K, f):  # q-free cos4 amplitude of K f with the mean flux removed
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
big = {round(x["Lambda"], 4): x for x in json.load(open(D / "bigbox2_corrected.json"))["rows"]}
ot = {round(x["Lambda"], 4): x for x in json.load(open(D / "outer_tangential.json"))}
out = []
for lam in (0.125, 0.1667, 0.25, 0.35):
    q = 2 * lam; L4 = round(lam, 4)
    C = json.load(open(D / f"curved2_{lam}.json"))["rows"]; th = np.array([r["theta"] for r in C])
    K, Gm = ext(th, np.array([r["K"] for r in C])), ext(th, np.array([r["Gamma"] for r in C]))
    sl = q * amp4(ext(th, np.array([r["dJ_l"] for r in C])))
    CM = json.load(open(D / f"cmoment_{lam}.json"))["rows"]
    Z4 = amp4(ext(np.array([r["theta"] for r in CM]), np.array([r["M"] for r in CM])))
    m0 = json.load(open(D / f"curved_{lam}.json"))["m4_O1"]
    V0 = ot[L4]["ut_l_inf"]
    m1G = q * kin(K, -Gm)
    alpha = q * kin(K, np.cos(4 * g)) * (-10 * NU / cl2)   # d m1 / d(m_l): feedback coefficient
    m1_asym = m1G + alpha * (RHO_L * V0 + m0)                # O(1/R) coefficient (feedback of m0 and V0)
    A_asym = -NU * m1_asym / SIG - Z4 / SIG
    b = big[L4]; R = np.array(b["R"]); a4R = np.array(b["a4R"])
    # full: m (1 - alpha/R) = m0 + (m1G + alpha rho_l V0)/R + alpha s_l/R^2
    m = (m0 + (m1G + alpha * RHO_L * V0) / R + alpha * sl / R**2) / (1 - alpha / R)
    pred = -NU * R * m / SIG - Z4 / SIG
    Bp, Ap = np.polyfit(R, pred, 1); Bm, Am = np.polyfit(R, a4R, 1)
    r = dict(Lambda=lam, alpha=alpha, m1_Gamma=m1G, m1_asym=m1_asym, A_asym=A_asym, B_closure=-NU * m0 / SIG, R=R.tolist(),
             a4R_meas=a4R.tolist(), a4R_pred=pred.tolist(), A_fit_pred=Ap, B_fit_pred=Bp, A_fit_meas=Am, B_fit_meas=Bm)
    out.append(r)
    print(f"Lambda {lam}: feedback alpha {alpha:+.2f} lu; m1 asymptotic {m1_asym:+.4f} -> A_asym {A_asym:+.4f}, B {-NU * m0 / SIG:+.5f}")
    print(f"   a4 R meas {np.round(a4R, 4)} | pred {np.round(pred, 4)} | linear fits R 20-60: A pred {Ap:+.4f} meas {Am:+.4f}; B pred {Bp:+.5f} meas {Bm:+.5f}")
json.dump(out, open(D / "feedback_predict.json", "w"), indent=1)
