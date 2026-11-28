"""Curvature response Gamma(theta) of the interface and the 1/R flux m1 it predicts.

For each Lambda (TRT tau+ = 1, q = 2 Lambda): rho*(theta), K(theta) of the continuous flat interfaces
(theory/cflat.py); the O(1) drop flux J(theta) = K (rho_l0 - rho*) with zero mean; then, at each orientation,
the first-order curved inner problem (theory/curved.py) at zero flux gives Gamma(theta) = d rho_l / d kappa,
for the static family and for the family carrying J(theta).
Drop at order 1/R: J1(theta) = K(theta) (rho_l1 - Gamma(theta)) with zero mean, so
    rho_l1 = <K Gamma>/<K>  (isotropic liquid shift, measured 0.470 on the drops),
    m1 = q [K (rho_l1 - Gamma)]_4  (cos 4theta amplitude; measured -0.016 .. -0.029).
Usage: curved_scan.py LAMBDA [LAMBDA ...]   (writes data/closure/curved_<LAMBDA>.json)"""
import json
import sys
from pathlib import Path

import numpy as np

import cflat
import curved

ROOT = Path(__file__).resolve().parents[1]
THETAS = np.radians([2, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 43]) + 0.00123


def avg(th, v):
    g = np.linspace(0, np.pi / 4, 4001)
    return np.trapezoid(np.interp(g, th, v), g) / (np.pi / 4)


def amp4(th, v):
    g = np.linspace(0, np.pi / 4, 4001)
    return 2 * np.trapezoid(np.interp(g, th, v) * np.cos(4 * g), g) / (np.pi / 4)


if __name__ == "__main__":
    for lam in map(float, sys.argv[1:]):
        q = 2 * lam
        rows = []
        for th in THETAS:
            o = cflat.kinetic(th, lam, q=q)
            rows.append(dict(theta=float(th), rho_star=o["rho_star"], K=o["K"], kin_err=o["err"]))
            print(f"Lambda {lam} theta {np.degrees(th):6.2f}: rho* {o['rho_star']:.7f} K {o['K']:+.4f}", flush=True)
        th = np.array([x["theta"] for x in rows])
        K = np.array([x["K"] for x in rows])
        rs = np.array([x["rho_star"] for x in rows])
        rho_l0 = avg(th, K * rs) / avg(th, K)
        for x in rows:
            x["Jhat"] = x["K"] * (rho_l0 - x["rho_star"])
        for x in rows:
            for fam, Jn0 in (("static", 0.0), ("flux", x["Jhat"])):
                cv = curved.Curved(x["theta"], lam, q=q).family(Jn0=Jn0)
                o = cv.solve()
                x[f"Gamma_{fam}"] = o["d_rho_l"]
                x[f"dpv_{fam}"] = o["dp_v"]
                x[f"laplace_{fam}"] = o["laplace"]
                x[f"dJ_lv_{fam}"] = [o["dJn_l"], o["dJn_v"]]
                x[f"resid_{fam}"] = o["lin_resid"]
            print(f"Lambda {lam} theta {np.degrees(x['theta']):6.2f}: J {x['Jhat']:+.2e}  Gamma static {x['Gamma_static']:.4f} "
                  f"flux {x['Gamma_flux']:.4f}  laplace {x['laplace_static']:.4f}  dp_v {x['dpv_static']:.4f}", flush=True)
        summ = dict(Lambda=lam, rho_l0=rho_l0, rows=rows)
        for fam in ("static", "flux"):
            Gm = np.array([x[f"Gamma_{fam}"] for x in rows])
            rl1 = avg(th, K * Gm) / avg(th, K)
            J1 = K * (rl1 - Gm)
            summ[f"rho_l1_{fam}"] = rl1
            summ[f"m1_{fam}"] = q * amp4(th, J1)
            summ[f"Gamma4_{fam}"] = amp4(th, Gm)
            summ[f"m4_O1"] = q * amp4(th, np.array([x["Jhat"] for x in rows]))
        print(f"Lambda {lam}: rho_l1 static {summ['rho_l1_static']:.4f} flux {summ['rho_l1_flux']:.4f} (drops 0.470);  "
              f"m1 static {summ['m1_static']:+.4f} flux {summ['m1_flux']:+.4f};  Gamma4 {summ['Gamma4_static']:+.4f} / "
              f"{summ['Gamma4_flux']:+.4f};  m4 {summ['m4_O1']:+.2e}", flush=True)
        json.dump(summ, open(ROOT / f"data/closure/curved_{lam}.json", "w"), indent=1)
