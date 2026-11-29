"""Normal sector on the drops, without ring extrapolation: mode-4 pressure of each bulk phase fitted with its harmonic
(Stokes) form (r^4 in the liquid, r^-4 in the vapour), extrapolated to r = R; liquid-side flux from the liquid Stokes
fit. Then the O(1/R) kinetic relation in its two forms with the inner problem (data/closure/curved2_<Lambda>.json):
  liquid form:  m1 = q [K (rho_l1 + R P4_l cos4t / c_l^2 - Gamma)]_4
  vapour form:  m1 = q [K (p_v1 + R P4_v cos4t - pi)]_4 / c_l^2       (mean flux zero)
Usage: gamma_check.py DIR LAMBDA [...] -> data/closure/gamma_check.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from drop_diagnostics import analyse  # noqa: E402
from interface_stress import conditions  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
G = -5.5
def dpdrho(r): return 1 / 3 + G / 3 * (1 - np.exp(-r)) * np.exp(-r)
g = np.linspace(0, np.pi / 4, 4001)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
def avg(f): return np.trapezoid(f, g) / (np.pi / 4)
def amp4(f): return 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)
d = Path(sys.argv[1]); out = []
p = ROOT / "data/closure/gamma_check.json"
old = {round(x["Lambda"], 4): x for x in json.load(open(p))} if p.exists() else {}
for lam in sys.argv[2:]:
    q = 2 * float(lam); rows = []
    for Rt in (20, 30, 40, 60):
        acc = []
        for k in range(4):
            f = str(d / f"ob_L{8 * Rt}_R{Rt}_k{k}_{lam}.bin")
            m, t = analyse(f, 8 * Rt, G); R = m["Req"]; r, p4 = t[:, 0], t[:, 3]
            liq = (r >= 4) & (r <= R - 6); vap = (r >= R + 6) & (r <= R + 25)
            cl = np.linalg.lstsq(r[liq, None] ** 4, p4[liq], rcond=None)[0][0]
            cv = np.linalg.lstsq(r[vap, None] ** -4.0, p4[vap], rcond=None)[0][0]
            el = np.linalg.norm(cl * r[liq] ** 4 - p4[liq]) / np.linalg.norm(p4[liq])
            ev = np.linalg.norm(cv * r[vap] ** -4.0 - p4[vap]) / np.linalg.norm(p4[vap])
            st = conditions(f, 8 * Rt)
            acc.append(dict(R=R, P4l=cl * R**4, P4v=cv * R**-4.0, err_l=el, err_v=ev, m_l=st["m_l"], m_v=st["m_v"]))
        rows.append({k2: float(np.mean([x[k2] for x in acc])) for k2 in acc[0]})
    R = np.array([x["R"] for x in rows]); col = lambda k2: np.array([x[k2] for x in rows])  # noqa: E731
    RP4l, RP4v = R * col("P4l"), R * col("P4v")
    fl, fv = np.polyfit(1 / R, RP4l, 1), np.polyfit(1 / R, RP4v, 1)
    C2 = json.load(open(ROOT / f"data/closure/curved2_{float(lam)}.json"))["rows"]
    th = np.array([x["theta"] for x in C2])
    K, Gm, pi = ext(th, np.array([x["K"] for x in C2])), ext(th, np.array([x["Gamma"] for x in C2])), ext(th, np.array([x["dp_v"] for x in C2]))
    cl2 = dpdrho(2.2477)
    res = dict(Lambda=float(lam), R=R.tolist(), RP4_l=RP4l.tolist(), RP4_v=RP4v.tolist(), m_l=col("m_l").tolist(), m_v=col("m_v").tolist(), fit_err_l=col("err_l").tolist(), fit_err_v=col("err_v").tolist())
    for tag, Pl, Pv in (("inf", fl[1], fv[1]), ("R60", RP4l[-1], RP4v[-1])):
        fL = K * (Pl * np.cos(4 * g) / cl2 - Gm); fL -= avg(fL) / avg(K) * K
        fV = K * (Pv * np.cos(4 * g) - pi) / cl2; fV -= avg(fV) / avg(K) * K
        f0 = K * (-Gm); f0 -= avg(f0) / avg(K) * K
        res[f"m1_liquid_form_{tag}"] = q * amp4(fL); res[f"m1_vapour_form_{tag}"] = q * amp4(fV); res["m1_no_pressure"] = q * amp4(f0)
    ml1 = np.polyfit(1 / R, col("m_l"), 1)[0]; mv1 = np.polyfit(1 / R, col("m_v"), 1)[0]
    dJl, dJv = ext(th, np.array([x["dJ_l"] for x in C2])), ext(th, np.array([x["dJ_v"] for x in C2]))
    res.update(side_l=q * amp4(dJl), side_v=q * amp4(dJv))
    res.update(m1_l_stokes=ml1, m1_v_stokes=mv1, Gamma4=amp4(Gm), pi4=amp4(pi))
    old[round(float(lam), 4)] = res
    print(f"Lambda {lam}: R P4_l {np.round(RP4l, 5)} (fit err {np.round(col('err_l'), 3)}) -> {fl[1]:+.5f}; R P4_v {np.round(RP4v, 5)} "
          f"(err {np.round(col('err_v'), 3)}) -> {fv[1]:+.5f}")
    print(f"   inner Gamma_4 {amp4(Gm):+.4f}, pi_4 {amp4(pi):+.5f}; liquid density drive R P4_l/c_l^2 = {fl[1] / cl2:+.4f}")
    print(f"   m1: no pressure {res['m1_no_pressure']:+.4f} | liquid form {res['m1_liquid_form_inf']:+.4f} (R60 {res['m1_liquid_form_R60']:+.4f}) | "
          f"vapour form {res['m1_vapour_form_inf']:+.4f} (R60 {res['m1_vapour_form_R60']:+.4f}) | drops: liquid {ml1:+.4f} vapour {mv1:+.4f} avg {(ml1 + mv1) / 2:+.4f}", flush=True)
    for tag in ("inf", "R60"):
        print(f"   sides ({tag}): liquid form -> liquid {res['m1_liquid_form_' + tag] + res['side_l']:+.4f} vapour {res['m1_liquid_form_' + tag] + res['side_v']:+.4f}; "
              f"vapour form -> liquid {res['m1_vapour_form_' + tag] + res['side_l']:+.4f} vapour {res['m1_vapour_form_' + tag] + res['side_v']:+.4f}")
json.dump(sorted(old.values(), key=lambda x: x["Lambda"]), open(p, "w"), indent=1)
