"""Drop a4(R) against the inner prediction at each R, with B fixed to the closure value (no free intercept):
a4_pred(R) = -nu m0/sigma + [-nu m1_pred(R)/sigma - Z4/sigma]/R, m0 = q[J_hat]_4 (closure),
m1_pred(R) = q[K(R P4_l(R) cos4t/c_l^2 - Gamma)]_4 (data/closure/gamma_check.json, curved2_*.json),
Z4 from data/closure/cmoment_*.json. Measured: data/closure/bigbox2_corrected.json. -> data/closure/fixedB_compare.json"""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/closure"
NU, SIG, G = 1 / 6, 0.0636, -5.5
cl2 = 1 / 3 + G / 3 * (1 - np.exp(-2.2477)) * np.exp(-2.2477)
g = np.linspace(0, np.pi / 4, 4001)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
big = {round(x["Lambda"], 4): x for x in json.load(open(D / "bigbox2_corrected.json"))["rows"]}
dm = {(t["Lambda"], t["Rt"]): t["pred_mean"] for t in json.load(open(D / "terrace_linear.json"))}
out = []
for x in json.load(open(D / "gamma_check.json")):
    lam = x["Lambda"]; q = 2 * lam; L4 = round(lam, 4)
    C = json.load(open(D / f"curved2_{lam}.json"))["rows"]; th = np.array([r["theta"] for r in C])
    K = ext(th, np.array([r["K"] for r in C])); Gm = ext(th, np.array([r["Gamma"] for r in C]))
    CM = json.load(open(D / f"cmoment_{lam}.json"))["rows"]
    Z4 = amp4(ext(np.array([r["theta"] for r in CM]), np.array([r["M"] for r in CM])))
    m0 = json.load(open(D / f"curved_{lam}.json"))["m4_O1"]
    B = -NU * m0 / SIG
    b = big[L4]; R = np.array(b["R"]); a4R = np.array(b["a4R"])
    Ap = []
    for P in np.array(x["RP4_l"]) + 10 * NU * np.array([dm[x["Lambda"], r] for r in (20, 30, 40, 60)]):  # offset term removed (Eq. pliq)
        f = K * (P * np.cos(4 * g) / cl2 - Gm); f -= avg(f) / avg(K) * K
        Ap.append(-NU * q * amp4(f) / SIG - Z4 / SIG)
    Ap = np.array(Ap)
    Ameas_fixB = a4R - B * R            # = A_eff(R) with B fixed to the closure value
    r = dict(Lambda=lam, R=R.tolist(), B_pred=B, B_lin=b["B_lin"], A_lin=b["A_lin"], A_pred_R=Ap.tolist(),
             A_meas_fixedB_R=Ameas_fixB.tolist(), a4R_meas=a4R.tolist(), a4R_pred=(B * R + Ap).tolist())
    out.append(r)
    print(f"Lambda {lam}: B closure {B:+.5f} (linear fit {b['B_lin']:+.5f}); A from linear fit {b['A_lin']:+.4f}")
    print("    R      a4R meas   a4R pred   | A_eff (B fixed)  A pred")
    for i in range(len(R)):
        print(f"   {R[i]:5.1f}  {a4R[i]:+.4f}    {B * R[i] + Ap[i]:+.4f}    |  {Ameas_fixB[i]:+.4f}        {Ap[i]:+.4f}")
json.dump(out, open(D / "fixedB_compare.json", "w"), indent=1)
