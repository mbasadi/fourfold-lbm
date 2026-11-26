"""Angular profile of the mass flux through the interface of the large offset-averaged drops
(cloud/bigbox2_jobs.sh), compared with the flat-interface prediction J(theta) (theory/closure2.py).
For each drop: radial mass flux j_r on the circle r = R_eq + d (d = -3, 0, +3), on 1440 rays;
folded into [0, 45 deg] using the fourfold and mirror symmetries; averaged over the four initial
radii. Extrapolated pointwise in 1/R from R = 40 and 60. Usage: flux_profile.py DIR LAMBDA"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "theory"))
import an  # noqa: E402

d, lam = Path(sys.argv[1]), sys.argv[2]
th = 2 * np.pi * np.arange(1440) / 1440
fold_t = np.linspace(0, np.pi / 4, 46)


def fold(v):
    t = np.mod(th, np.pi / 2)
    t = np.where(t > np.pi / 4, np.pi / 2 - t, t)
    idx = np.clip(np.round(t / (np.pi / 4) * 45).astype(int), 0, 45)
    out = np.zeros(46)
    cnt = np.zeros(46)
    np.add.at(out, idx, v)
    np.add.at(cnt, idx, 1)
    return out / cnt


prof = {}
for rt in (30, 40, 60):
    acc = []
    for k in range(4):
        L = 8 * rt
        f = d / f"ob_L{L}_R{rt}_k{k}_{lam}.bin"
        a = an.load(str(f), L)
        rho, ux, uy = a[0], a[1], a[2]
        m = an.measure(rho)
        c, R = np.array(m["centre"]), m["Req"]
        rows = []
        for dd in (-3.0, 0.0, 3.0):
            r = R + dd
            yy, xx = c[0] + r * np.sin(th), c[1] + r * np.cos(th)
            jx = map_coordinates(rho * ux, [yy, xx], order=3, mode="grid-wrap")
            jy = map_coordinates(rho * uy, [yy, xx], order=3, mode="grid-wrap")
            rows.append(fold(jx * np.cos(th) + jy * np.sin(th)))
        acc.append((R, rows))
    prof[rt] = (np.mean([x[0] for x in acc]), np.mean([x[1] for x in acc], axis=0))
R40, p40 = prof[40]
R60, p60 = prof[60]
m0 = (R60 * p60 - R40 * p40) / (R60 - R40)  # pointwise m = m0 + m1/R
p = json.load(open(ROOT / "data/closure/closure2_G-5.5.json"))
rows = [json.loads(line) for line in open(ROOT / "data/closure/orient_G-5.5.jsonl") if abs(json.loads(line)["Lambda"] - float(lam)) < 1e-3]
pr = [x for x in p if abs(x["Lambda"] - float(lam)) < 1e-3][0]
rows = sorted(rows, key=lambda r: r["theta"])
tt = np.array([r["theta"] for r in rows])
J = np.array([r["K"] * (pr["rho_l0"] - r["rho_star"]) for r in rows]) * 2 * float(lam)  # physical m (tau+=1)
Jg = np.interp(fold_t, tt, J)
print(f"Lambda {lam}: theta(deg), m at R=40 / R=60 (d=-3, 0, +3), m0 extrapolated (d=0), predicted m(theta)")
for i in range(0, 46, 3):
    print(f"{np.degrees(fold_t[i]):5.1f}  " + " ".join(f"{x:+.2e}" for x in p40[:, i]) + " | " + " ".join(f"{x:+.2e}" for x in p60[:, i]) +
          f" | m0 {m0[1, i]:+.2e}  pred {Jg[i]:+.2e}")
for nh in (4, 8, 12):
    w = np.cos(nh * fold_t)
    amp = lambda v: 2 * np.trapezoid(v * w, fold_t) / (np.pi / 4)  # noqa: E731
    print(f"cos{nh}: m0 (d=0) {amp(m0[1]):+.2e}  R40 {amp(p40[1]):+.2e}  R60 {amp(p60[1]):+.2e}  pred {amp(Jg):+.2e}")
json.dump(dict(theta=fold_t.tolist(), m40=p40.tolist(), m60=p60.tolist(), m0=m0.tolist(), pred=Jg.tolist()),
          open(ROOT / f"data/closure/flux_profile_{lam}.json", "w"))
