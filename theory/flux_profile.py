"""Angular profile of the mass flux through the interface of the large offset-averaged drops
(cloud/bigbox2_jobs.sh), compared with the flat-interface prediction J(theta) (theory/closure2.py).
For each drop: radial mass flux j_r on the circle r = R_eq + d (d = -3, 0, +3), on 1440 rays;
folded into [0, 45 deg] using the fourfold and mirror symmetries; averaged over the four initial
radii. Extrapolated pointwise in 1/R from R = 40 and 60 ("slow": straight line through R = 60, 90, and 140). Usage: flux_profile.py DIR LAMBDA [sym]
With "sym": the drops held on a node (solver/sc2d_sym.c), whose four radii sample the lattice offsets evenly; written
to data/closure/flux_profile_sym_<LAMBDA>.json. With "slow": the same drops at tau+ = 1 and 2, combined to remove the
terms of second order in the velocity, m = m(tau2) - [m(tau1) - m(tau2)]/8 (R = 140: tau+ = 2 and 4; fluxes times nu/(1/6)); written to
data/closure/flux_profile_slow_<LAMBDA>.json."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "theory"))
import an  # noqa: E402

d, lam = Path(sys.argv[1]), sys.argv[2]
SYM = len(sys.argv) > 3
SLOW = SYM and sys.argv[3] == "slow"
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


def average(rt, prefix="", ks=range(4)):
    acc = []
    for k in ks:
        L = (6 if rt >= 90 else 8) * rt
        f = d / f"ob_L{L}_R{rt}_k{k}_{lam}.bin"
        if SYM:
            f = d / f"{prefix}G-5.5_L{lam}_R{rt}_k{k}.bin"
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
    return np.mean([x[0] for x in acc]), np.mean([x[1] for x in acc], axis=0)

prof = {rt: average(rt) for rt in ((40, 60) if SYM else (30, 40, 60))}
if SLOW:
    for rt in (40, 60):
        R2, p2 = average(rt, "T2_")
        prof[rt] = ((prof[rt][0] + R2) / 2, 3 * p2 - (prof[rt][1] - 3 * p2) / 8)
    # R = 90: four offsets at tau+ = 2, the small difference between the viscosities from two of them
    R2, p2 = average(90, "T2_")
    prof[90] = (R2, 3 * p2 - (average(90, "", (0, 2))[1] - 3 * average(90, "T2_", (0, 2))[1]) / 8)
R40, p40 = prof[40]
R60, p60 = prof[60]
m0 = (R60 * p60 - R40 * p40) / (R60 - R40)  # pointwise m = m0 + m1/R
if SLOW:  # the two largest radii with four offsets
    # R = 140: four offsets at tau+ = 2, the difference between tau+ = 2 and 4 from one of them
    R2, p2 = average(140, "T2_")
    prof[140] = (R2, 3 * p2 - 49 / 40 * (3 * average(140, "T2_", (0,))[1] - 7 * average(140, "T4_", (0,))[1]))
    line = lambda a, b: (prof[b][0] * prof[b][1] - prof[a][0] * prof[a][1]) / (prof[b][0] - prof[a][0])  # noqa: E731
    m0_60_90, m0_90_140 = line(60, 90), line(90, 140)
    W = np.linalg.pinv(np.array([[1, 1 / prof[r][0]] for r in (60, 90, 140)]))[0]
    m0 = sum(w * prof[r][1] for w, r in zip(W, (60, 90, 140)))
p = json.load(open(ROOT / "data/closure/closure2_G-5.5.json"))
rows = [json.loads(line) for line in open(ROOT / "data/closure/orient_G-5.5.jsonl") if abs(json.loads(line)["Lambda"] - float(lam)) < 1e-3]
pr = [x for x in p if abs(x["Lambda"] - float(lam)) < 1e-3][0]
rows = sorted(rows, key=lambda r: r["theta"])
tt = np.array([r["theta"] for r in rows])
J = np.array([r["K"] * (pr["rho_l0"] - r["rho_star"]) for r in rows]) * 2 * float(lam)  # physical m (tau+=1)
Jg = CubicSpline(tt, J, bc_type=((1, 0.0), (1, 0.0)))(fold_t)
print(f"Lambda {lam}: theta(deg), m at R=40 / R=60 (d=-3, 0, +3), m0 extrapolated (d=0), predicted m(theta)")
for i in range(0, 46, 3):
    print(f"{np.degrees(fold_t[i]):5.1f}  " + " ".join(f"{x:+.2e}" for x in p40[:, i]) + " | " + " ".join(f"{x:+.2e}" for x in p60[:, i]) +
          f" | m0 {m0[1, i]:+.2e}  pred {Jg[i]:+.2e}")
for nh in (4, 8, 12):
    w = np.cos(nh * fold_t)
    amp = lambda v: 2 * np.trapezoid(v * w, fold_t) / (np.pi / 4)  # noqa: E731
    print(f"cos{nh}: m0 (d=0) {amp(m0[1]):+.2e}  R40 {amp(p40[1]):+.2e}  R60 {amp(p60[1]):+.2e}  pred {amp(Jg):+.2e}")
if SLOW:
    w = np.cos(4 * fold_t)
    for nm, v in (("60, 90", m0_60_90[0]), ("90, 140", m0_90_140[0]), ("60, 90, 140", m0[0])):
        print(f"d = -3, R = {nm}: amplitude ratio {np.trapezoid(v * w, fold_t) / np.trapezoid(Jg * w, fold_t):.3f}, largest departure {np.abs(v - Jg).max() * 1e4:.2f}e-4, rms {np.sqrt(np.mean((v - Jg) ** 2)) * 1e4:.2f}e-4, peak {np.abs(Jg).max() * 1e4:.1f}e-4")
json.dump(dict(theta=fold_t.tolist(), m40=p40.tolist(), m60=p60.tolist(), m0=m0.tolist(), pred=Jg.tolist()),
          open(ROOT / f"data/closure/flux_profile_{'slow_' if SLOW else 'sym_' if SYM else ''}{lam}.json", "w"))
