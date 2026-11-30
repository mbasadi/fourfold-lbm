"""Diagnose the 1/R error: liquid-form vs vapour-form kinetic relations for drops and bubbles at each R.
drop:   m1 = q[K(D cos4t - Gamma)]_dm            = q[K(Pv cos4t - pi)]_dm / c_l^2
bubble: m1 = -q[K(D_b cos4t + Gamma_b)]_dm       = -q[K(Pv_b cos4t + pi_b)]_dm / c_l^2
(D = R p4,l / c_l^2, Pv = R p4,v; Gamma, pi per unit kappa of the code; bubble family carries its own liquid velocity).
Measured: R (m - m4) with m4 = +-closure. -> data/closure/forms_compare.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; DD = ROOT / "data/closure"
sys.path.insert(0, str(ROOT / "theory")); sys.path.insert(0, str(ROOT / "analysis"))
import an, drop_diagnostics as dd  # noqa: E402
CL2 = 0.16012; G = -5.5
g = np.linspace(0, np.pi / 4, 4001)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
orig = an.measure
def pv_inside(f, L):   # bubble: interior vapour pressure, harmonic r^4 fit, R p4 at R
    dd.an.measure = lambda rho, *a, **k: orig(rho.max() + rho.min() - rho, *a, **k)
    m, t = dd.analyse(f, L, G); R = m["Req"]; r, p4 = t[:, 0], t[:, 3]
    sel = (r >= 4) & (r <= R - 6); c = np.linalg.lstsq(r[sel, None] ** 4.0, p4[sel], rcond=None)[0][0]
    dd.an.measure = orig
    return c * R**5
out = []
gc = {round(x["Lambda"], 4): x for x in json.load(open(DD / "gamma_check.json"))}
ba = {round(x["Lambda"], 4): x for x in json.load(open(DD / "bubbles_aws.json"))}
for lam in (0.125, 0.25):
    L4 = round(lam, 4); q = 2 * lam
    C = json.load(open(DD / f"curved2_{lam}.json"))["rows"]; th = np.array([x["theta"] for x in C])
    K = ext(th, np.array([x["K"] for x in C])); Gd = ext(th, np.array([x["Gamma"] for x in C])); pid = ext(th, np.array([x["dp_v"] for x in C]))
    Cb = json.load(open(DD / f"curved_bubble_{lam}.json"))["rows"]; thb = np.array([x["theta"] for x in Cb])
    Gb = ext(thb, np.array([x["Gamma"] for x in Cb])); pib = ext(thb, np.array([x["dp_v"] for x in Cb]))
    m4 = json.load(open(DD / f"curved_{lam}.json"))["m4_O1"]
    qK = q * kin(K, np.cos(4 * g))
    x = gc[L4]
    print(f"Lambda {lam}: Gamma_4 drop {amp4(Gd):+.4f} bubble {amp4(Gb):+.4f}; pi_4 drop {amp4(pid):+.5f} bubble {amp4(pib):+.5f}")
    rows = []
    for R, ml, mv, P, Pv in zip(x["R"], x["m_l"], x["m_v"], x["RP4_l"], x["RP4_v"]):
        meas = R * ((ml + mv) / 2 - m4)
        liq = qK * P / CL2 - q * kin(K, Gd); vap = (qK * Pv - q * kin(K, pid)) / CL2
        rows.append(dict(kind="drop", R=R, meas=meas, liq=liq, vap=vap))
        print(f"   drop   R {R:5.1f}: R(m - m4) {meas:+.4f} | liquid form {liq:+.4f} | vapour form {vap:+.4f}")
    for row in ba[L4]["rows"]:
        R = row["R"]; Rt = int(round(R / 10) * 10) if R > 25 else 20
        Rt = min((20, 30, 40, 60), key=lambda a: abs(a - R))
        Pvb = np.mean([pv_inside(f"/tmp/bubaws/bub_L{8 * Rt}_R{Rt}_k{k}_{'0.125' if lam == 0.125 else '0.25'}.bin", 8 * Rt) for k in range(4)])
        meas = R * (row["m"] + m4)
        liq = -qK * row["Rp4_liq"] / CL2 - q * kin(K, Gb); vap = -(qK * Pvb + q * kin(K, pib)) / CL2
        liq_inv = -qK * row["Rp4_liq"] / CL2 + q * kin(K, Gd)  # bubble with the inverted drop family (naive)
        rows.append(dict(kind="bubble", R=R, meas=meas, liq=liq, vap=vap, liq_inv=liq_inv, Pv=Pvb))
        print(f"   bubble R {R:5.1f}: R(m - m4) {meas:+.4f} | liquid form {liq:+.4f} (inverted family {liq_inv:+.4f}) | vapour form {vap:+.4f}  [R p4,v {Pvb:+.5f}]")
    out.append(dict(Lambda=L4, rows=rows))
json.dump(out, open(DD / "forms_compare.json", "w"), indent=1)
