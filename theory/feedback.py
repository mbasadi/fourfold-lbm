"""Step 1 of the 1/R flux: feedback of the bulk pressures at the interface on the kinetic relation.

Order-1/R kinetic relation. On a flat interface the flux is set by the liquid state, J = K (rho_l - rho*),
with p_l = p_v. On a curved interface p_l != p_v, and the driving is the departure from local
(Gibbs-Thomson) coexistence. Linearizing around coexistence with the weights of the two pressures fixed
by the flat limit (p_l = p_v -> D = delta rho_l) and by equilibrium (D = 0 when the chemical potentials agree):
    D = [delta p_v - eps (delta p_l - delta p_v)] / c_l^2,   eps = rho_v/(rho_l - rho_v)  (thermodynamic)
                                                             or w_l/(w_v - w_l), w = psi'/psi^2 (Shan-Chen).
So the flux responds mainly to the vapour pressure at the interface. On a drop the mode-4 bulk pressures
at r = R (order 1/R) then add Delta J(theta) = K(theta) D_4 cos 4theta (zero net flux kept), i.e.
    m_1(feedback) = q * dJ4/dD4 * (R D_4).
This script (1) extracts, from each large drop, the fourfold bulk pressure in each phase extrapolated to R
(harmonic r^4 inside, r^-4 outside, as for Stokes flow) and the isotropic densities; (2) checks the
Gibbs-Thomson weight eps from the drift of the vapour density with R; (3) predicts the 1/R flux from the
measured interface pressures and compares with the measured m_1.
Usage: feedback.py DIR   (drops ob_L*_R*_k*_LAMBDA.bin)"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
from drop_diagnostics import analyse  # noqa: E402
from interface_stress import conditions  # noqa: E402

G, RHO_L, RHO_V, SIGMA, NU = -5.5, 2.2469301651685667, 0.055759661281720184, 0.059, 1 / 6


def dpdrho(r):
    psi, dpsi = 1 - np.exp(-r), np.exp(-r)
    return 1 / 3 + G / 3 * psi * dpsi


def eps_weights():
    w = lambda r: np.exp(-r) / (1 - np.exp(-r)) ** 2  # noqa: E731
    return dict(thermo=RHO_V / (RHO_L - RHO_V), shan_chen=w(RHO_L) / (w(RHO_V) - w(RHO_L)))


def drop_pressures(path, L, gap=5.0, width=14.0):
    m, t = analyse(path, L, G)
    R = m["Req"]
    r, p4 = t[:, 0], t[:, 3]
    liq = (r >= 4) & (r <= R - gap)
    vap = (r >= R + gap) & (r <= R + gap + width)
    cl = np.linalg.lstsq(np.c_[r[liq] ** 4], p4[liq], rcond=None)[0][0]
    cv = np.linalg.lstsq(np.c_[r[vap] ** -4.0], p4[vap], rcond=None)[0][0]
    resl = np.linalg.norm(p4[liq] - cl * r[liq] ** 4) / np.linalg.norm(p4[liq])
    resv = np.linalg.norm(p4[vap] - cv * r[vap] ** -4.0) / np.linalg.norm(p4[vap])
    return dict(R=R, pl4=cl * R**4, pv4=cv * R**-4.0, fit_l=resl, fit_v=resv)


def kinetic_gain(lam):
    """dJ4/dD4 for J(theta) = K(theta)(c + D4 cos 4theta - rho*(theta)) with zero net flux (orientation rows)."""
    rows = [json.loads(x) for x in open(ROOT / "data/closure/orient_G-5.5.jsonl")]
    rows = [x for x in rows if abs(x["Lambda"] - lam) < 1e-3 and "K" in x]
    byth = {}
    for x in rows:
        th = float(np.arctan2(x["normal"][1], x["normal"][0]))
        byth.setdefault(round(th, 6), []).append(x["K"])
    th = np.array(sorted(byth))
    K = np.array([np.mean(byth[k]) for k in sorted(byth)])
    g = np.linspace(0, np.pi / 4, 4001)
    Kg = np.interp(g, th, K)
    # unit D4: J = K (c + cos4) ; zero mean -> c = -<K cos4>/<K>
    c = -np.trapezoid(Kg * np.cos(4 * g), g) / np.trapezoid(Kg, g)
    J = Kg * (c + np.cos(4 * g))
    return 2 * np.trapezoid(J * np.cos(4 * g), g) / (np.pi / 4), float(np.mean(K))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    per = defaultdict(list)
    for f in sorted(d.glob("ob_L*_R*_k*_*.bin")):
        parts = f.stem.split("_")
        L, Rn, lam = int(parts[1][1:]), int(parts[2][1:]), float(parts[4])
        pr = drop_pressures(f, L)
        co = conditions(str(f), L, sigma=SIGMA)
        pr.update(rho_l=co["rho_l"], rho_v=co["rho_v"], m=0.5 * (co["m_l"] + co["m_v"]), m_l=co["m_l"], m_v=co["m_v"],
                  ut_l=co["ut_l"], ut_v=co["ut_v"], a4=co["a4"])
        per[(lam, Rn)].append(pr)
    eps = eps_weights()
    cl2 = dpdrho(RHO_L)
    cv2 = dpdrho(RHO_V)
    out = []
    print(f"c_l^2 = {cl2:.4f}, c_v^2 = {cv2:.4f}; eps thermo {eps['thermo']:.4f}, Shan-Chen {eps['shan_chen']:.2e}")
    for lam in sorted({k[0] for k in per}):
        q = 2 * lam
        gain, Kmean = kinetic_gain(lam)
        Rs, rows = [], []
        for Rn in sorted({k[1] for k in per if k[0] == lam}):
            P = per[(lam, Rn)]
            avg = {k: float(np.mean([p[k] for p in P])) for k in P[0]}
            Rs.append(avg["R"])
            rows.append(avg)
        R = np.array(Rs)
        get = lambda k: np.array([x[k] for x in rows])  # noqa: E731
        pv4, pl4, m, rv, rl = get("pv4"), get("pl4"), get("m"), get("rho_v"), get("rho_l")
        D4 = {k: (pv4 - e * (pl4 - pv4)) / cl2 for k, e in eps.items()}
        m1_meas, m0 = np.polyfit(1 / R, m, 1)
        res = dict(Lambda=lam, R=R.tolist(), pv4R=(pv4 * R).tolist(), pl4R=(pl4 * R).tolist(), m=m.tolist(),
                   m1_meas=float(m1_meas), m0_meas=float(m0), gain=float(gain), K_mean=Kmean)
        for k in eps:
            res[f"m1_feedback_{k}"] = float(q * gain * np.mean(D4[k] * R))
        # isotropic vapour/liquid drift with R: delta p_v0 = eps sigma / R expected
        sv, _ = np.polyfit(1 / R, rv, 1)
        sl, _ = np.polyfit(1 / R, rl, 1)
        res.update(drv_dinvR=float(sv), drl_dinvR=float(sl), eps_from_vapour=float(sv * cv2 / SIGMA),
                   liquid_laplace_check=float(sl * cl2 / SIGMA))
        out.append(res)
        print(f"Lambda {lam}: R*p_v4 = {np.round(pv4 * R, 6)}  R*p_l4 = {np.round(pl4 * R, 6)}")
        print(f"   measured m = m0 + m1/R: m0 {m0:+.2e}  m1 {m1_meas:+.4f};  feedback m1 (eps thermo) {res['m1_feedback_thermo']:+.4f}, "
              f"(Shan-Chen) {res['m1_feedback_shan_chen']:+.4f};  gain dJ4/dD4 {gain:+.3f} (mean K {Kmean:+.3f})")
        print(f"   isotropic: d rho_v/d(1/R) {sv:+.2e} -> eps = {res['eps_from_vapour']:+.4f};  d rho_l/d(1/R) {sl:+.2e} -> "
              f"(c_l^2/sigma) x = {res['liquid_laplace_check']:+.3f} (1 + eps expected)")
    json.dump(out, open(ROOT / "data/closure/feedback.json", "w"), indent=1)
