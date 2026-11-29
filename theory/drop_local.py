"""Angle-by-angle test of the order-1/R kinetic relation on the large drops.

For each drop (R = 30, 40, 60; four initial radii): on rings r = R + d in the bulk of each phase
(d = 5..12 lu vapour, -12..-5 lu liquid), the radial mass flux j_r and the EOS pressure, folded into
[0, 45 deg]; per angle, linear extrapolation in d to the interface (d = 0) gives the outer flux m(theta)
(mean of the liquid and vapour extrapolations) and the vapour pressure p_v(theta) at r = R.
From R = 40 and 60: m = m0 + m1/R and p_v = p_v0 + p_v1/R, angle by angle.
Prediction from the curved inner problem (data/closure/curved_<Lambda>.json):
    m1_pred(theta) = q K(theta) [p_v1(theta) - pi(theta)] / c_l^2   (mean removed),
pi = zero-flux vapour pressure per unit curvature. Usage: drop_local.py DIR LAMBDA [LAMBDA ...]"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import an  # noqa: E402

G = -5.5
TH = 2 * np.pi * np.arange(1440) / 1440
FT = np.linspace(0, np.pi / 4, 46)


def fold(v):
    t = np.mod(TH, np.pi / 2)
    t = np.where(t > np.pi / 4, np.pi / 2 - t, t)
    idx = np.clip(np.round(t / (np.pi / 4) * 45).astype(int), 0, 45)
    out, cnt = np.zeros(46), np.zeros(46)
    np.add.at(out, idx, v)
    np.add.at(cnt, idx, 1)
    return out / cnt


def dpdrho(r):
    return 1 / 3 + G / 3 * (1 - np.exp(-r)) * np.exp(-r)


def drop(path, L):
    a = an.load(str(path), L)
    rho, ux, uy = a[0], a[1], a[2]
    m = an.measure(rho)
    c, R = np.array(m["centre"]), m["Req"]
    p = rho / 3 + G * (1 - np.exp(-rho)) ** 2 / 6
    out = {}
    for side, ds in (("v", np.arange(5.0, 12.01, 1.0)), ("l", -np.arange(5.0, 12.01, 1.0))):
        J, P, U = [], [], []
        for d in ds:
            r = R + d
            yy, xx = c[0] + r * np.sin(TH), c[1] + r * np.cos(TH)
            jx = map_coordinates(rho * ux, [yy, xx], order=3, mode="grid-wrap")
            jy = map_coordinates(rho * uy, [yy, xx], order=3, mode="grid-wrap")
            J.append(fold(jx * np.cos(TH) + jy * np.sin(TH)))
            P.append(fold(map_coordinates(p, [yy, xx], order=3, mode="grid-wrap")))
            vx = map_coordinates(ux, [yy, xx], order=3, mode="grid-wrap")
            vy = map_coordinates(uy, [yy, xx], order=3, mode="grid-wrap")
            ut_ = -vx * np.sin(TH) + vy * np.cos(TH)
            # fold the odd (sin 4theta-like) tangential velocity: sign flips under theta -> -theta and pi/2 - theta
            t = np.mod(TH, np.pi / 2); sgn = np.where(t > np.pi / 4, -1.0, 1.0)
            U.append(fold(ut_ * sgn))
        J, P, U = np.array(J), np.array(P), np.array(U)
        X = np.c_[np.ones(len(ds)), ds]
        out["m_" + side] = np.linalg.lstsq(X, J, rcond=None)[0][0]
        out["p_" + side] = np.linalg.lstsq(X, P, rcond=None)[0][0]
        out["u_" + side] = np.linalg.lstsq(X, U, rcond=None)[0][0]
    out["R"] = R
    return out


def amp4(v):
    return 2 * np.trapezoid(v * np.cos(4 * FT), FT) / (np.pi / 4)


def demean(v):
    return v - np.trapezoid(v, FT) / (np.pi / 4)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    res = []
    for lam in sys.argv[2:]:
        L_ = float(lam)
        q = 2 * L_
        per = {}
        for rt in (30, 40, 60):
            acc = [drop(d / f"ob_L{8 * rt}_R{rt}_k{k}_{lam}.bin", 8 * rt) for k in range(4)]
            per[rt] = {k: np.mean([x[k] for x in acc], axis=0) for k in acc[0]}
        R4, R6 = per[40]["R"], per[60]["R"]
        ext1 = lambda k: (per[40][k] - per[60][k]) / (1 / R4 - 1 / R6)  # noqa: E731
        ext0 = lambda k: (R6 * per[60][k] - R4 * per[40][k]) / (R6 - R4)  # noqa: E731
        m40 = 0.5 * (per[40]["m_l"] + per[40]["m_v"])
        m60 = 0.5 * (per[60]["m_l"] + per[60]["m_v"])
        m1 = (m40 - m60) / (1 / R4 - 1 / R6)
        m0 = (R6 * m60 - R4 * m40) / (R6 - R4)
        pv1 = ext1("p_v")
        pl1 = ext1("p_l")
        S = json.load(open(ROOT / f"data/closure/curved_{L_}.json"))
        rows = [x for x in S["rows"] if abs(x["laplace_static"] / 0.0635 - 1) < 0.08]
        th = np.array([x["theta"] for x in rows])
        th_e = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]])
        ex = lambda v: np.interp(FT, th_e, np.concatenate([v[::-1], v, v[::-1]]))  # noqa: E731
        K = ex(np.array([x["K"] for x in rows]))
        pi_s = ex(np.array([x["dpv_static"] for x in rows]))
        pi_f = ex(np.array([x["dpv_flux"] for x in rows]))
        Jhat = ex(np.array([x["Jhat"] for x in rows]))
        cl2 = dpdrho(2.2477)
        pred_f = demean(q * K * (demean(pv1) - pi_f) / cl2)
        pred_s = demean(q * K * (demean(pv1) - pi_s) / cl2)
        pred_pv_only = demean(q * K * demean(pv1) / cl2)
        r = dict(Lambda=L_, theta_deg=np.degrees(FT).tolist(), m1=demean(m1).tolist(), m0=m0.tolist(),
                 m0_pred=(q * Jhat).tolist(), pv1=demean(pv1).tolist(), pl1=demean(pl1).tolist(), pv1_raw=pv1.tolist(), pl1_raw=pl1.tolist(),
                 m1_raw=m1.tolist(), ml1=ext1("m_l").tolist(), mv1=ext1("m_v").tolist(),
                 ul0=ext0("u_l").tolist(), uv0=ext0("u_v").tolist(), pi_flux=pi_f.tolist(), K=K.tolist(),
                 m1_pred_flux=pred_f.tolist(), m1_pred_static=pred_s.tolist(), m1_pred_pv_only=pred_pv_only.tolist(),
                 m1_amp4=amp4(m1), m1_pred_amp4=amp4(pred_f), m0_amp4=amp4(m0), m_l_minus_m_v_R=(ext1("m_l") - ext1("m_v")).tolist())
        res.append(r)
        print(f"Lambda {L_}: cos4 amplitudes  m0 {amp4(m0):+.2e} (closure {amp4(q * Jhat):+.2e}); m1 {amp4(m1):+.4f} "
              f"(predicted {amp4(pred_f):+.4f}; vapour-pressure term alone {amp4(pred_pv_only):+.4f})")
        e1 = lambda k, a, b: (per[a][k] - per[b][k]) / (1 / per[a]["R"] - 1 / per[b]["R"])  # noqa: E731
        print(f"   split: m1 liquid side {amp4(e1('m_l', 40, 60)):+.4f}, vapour side {amp4(e1('m_v', 40, 60)):+.4f};  "
              f"from R 30/40: liquid {amp4(e1('m_l', 30, 40)):+.4f}, vapour {amp4(e1('m_v', 30, 40)):+.4f};  "
              f"m_l - m_v at R 30, 40, 60 (x R): " + ", ".join(f"{amp4(per[rt]['m_l'] - per[rt]['m_v']) * per[rt]['R']:+.4f}" for rt in (30, 40, 60)))
        r["m1_l"], r["m1_v"] = amp4(e1('m_l', 40, 60)), amp4(e1('m_v', 40, 60))
        print("   deg   m1 meas   m1 pred   | p_v1 meas  pi(theta)  | m0 meas   m0 closure")
        for deg in (0, 3, 6, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45):
            i = int(round(deg / 45 * 45))
            print(f"   {deg:3d}  {demean(m1)[i]:+.4f}   {pred_f[i]:+.4f}   | {demean(pv1)[i]:+.5f}  {pi_f[i]:+.5f}  | {m0[i]:+.2e}  {q * Jhat[i]:+.2e}")
    json.dump(res, open(ROOT / "data/closure/drop_local.json", "w"), indent=1)
