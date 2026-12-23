"""Effective curvature (Gamma) part of the 1/R flux at each radius, for drops and bubbles, with the O(1) flux fixed
by the closure (m4_b = -m4_d by lattice inversion) and the measured liquid-pressure drive D(R) = R p4,l/c_l^2:
   drop:   G_eff(R) = R (m - m4) - qK D(R)        (inner: -q[K Gamma]_dm, drop family)
   bubble: G_eff(R) = R (m - m4_b) + qK D_b(R)    (inner: -q[K Gamma_b]_dm, bubble family)
G_eff should be R-independent up to O(1/R); extrapolated linearly in 1/R. -> data/closure/gamma_eff.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
CL2 = 0.16012
g = np.linspace(0, np.pi / 4, 4001)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
gc = {round(x["Lambda"], 4): x for x in json.load(open(D / "gamma_check.json"))}
ba = {round(x["Lambda"], 4): x for x in json.load(open(D / "bubbles_aws.json"))}
out = []
for lam in (0.125, 0.1667, 0.25, 0.35):
    L4 = round(lam, 4); q = 2 * lam
    C = json.load(open(D / f"curved2_{lam}.json"))["rows"]; th = np.array([x["theta"] for x in C]); K = ext(th, np.array([x["K"] for x in C]))
    qK = q * kin(K, np.cos(4 * g)); m4 = json.load(open(D / f"curved_{lam}.json"))["m4_O1"]
    Gd_in = -q * kin(K, ext(th, np.array([x["Gamma"] for x in C])))
    fb = D / f"curved_bubble_{lam}.json"
    Gb_in = None
    if fb.exists():
        Cb = json.load(open(fb))["rows"]; Gb_in = -q * kin(ext(np.array([x["theta"] for x in Cb]), np.array([x["K"] for x in Cb])),
                                                          ext(np.array([x["theta"] for x in Cb]), np.array([x["Gamma"] for x in Cb])))
    x = gc[L4]; Rd = np.array(x["R"]); Gd = Rd * ((np.array(x["m_l"]) + np.array(x["m_v"])) / 2 - m4) - qK * np.array(x["RP4_l"]) / CL2
    rb = ba[L4]["rows"]; Rb = np.array([r["R"] for r in rb]); Gb = Rb * (np.array([r["m"] for r in rb]) + m4) + qK * np.array([r["Rp4_liq"] for r in rb]) / CL2
    fd, fbb = np.polyfit(1 / Rd, Gd, 1), np.polyfit(1 / Rb, Gb, 1)
    r = dict(Lambda=L4, drop_R=Rd.tolist(), drop_Geff=Gd.tolist(), drop_inf=fd[1], drop_inner=Gd_in,
             bubble_R=Rb.tolist(), bubble_Geff=Gb.tolist(), bubble_inf=fbb[1], bubble_slope=fbb[0], bubble_inner=Gb_in)
    out.append(r)
    print(f"Lambda {lam}: drop   G_eff {np.round(Gd, 4)} -> {fd[1]:+.4f} (+{fd[0]:.2f}/R); inner {Gd_in:+.4f}")
    print(f"              bubble G_eff {np.round(Gb, 4)} -> {fbb[1]:+.4f} (+{fbb[0]:.2f}/R); inner {Gb_in if Gb_in is None else round(Gb_in, 4)}")
json.dump(out, open(D / "gamma_eff.json", "w"), indent=1)
