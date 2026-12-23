"""Second-order R^-2 coefficients (Lambda 1/4) from the converged long-slab scan (AWS out/ + local runs).
Per profile and window [a, 56] with a = 16, 20, 24 lu (the plateau: values steady to ~0.1 from 5 to 41 deg; starts of
28-32 lu are noise-dominated): liquid density intercept (cubic), side fluxes from the bulk mass balance (liquid: cubic
source; vapour: {1, phi, phi^2, E, phi E}, E = exp(u_n phi / nu)); X_side = Jc_side - K Gamma.
b_side = q[X_side]_4 with zero mean flux (K-weighted) for drops, -(same) for bubbles (code frame).
Near the axis (theta < 5 deg) the flat-state extraction does not converge (2-3 deg diverge with the window, 4 deg
drifts): there the vicinal step spacing 1/theta is > 11 lu, and on the drops the arc |theta| < 5 deg is only 2-5 lu,
below the interface width, so the flat-state expansion does not apply. X is held at its value at the cutoff
theta_min = 4, 5, 6 deg; the spread is quoted as the near-axis uncertainty.
Compared with the drops' and bubbles' residual R^-2 coefficients with their own deformation and the 1/R flow removed
(r2_deformation_corrected_0.25.json).
Usage: inner2_scan_final.py data/closure/inner2_scan (drop_*.npz, bubble_*.npz) -> data/closure/inner2_scan_final_0.25.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/closure"
sys.path.insert(0, str(ROOT / "scripts"))
from inner2_converged import extract  # noqa: E402
q = 0.5
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def ext(th, v):
    th = np.r_[0.0, th]; v = np.r_[v[0], v]
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
cur = json.load(open(D / "curved_0.25.json"))["rows"]; K = ext(np.array([x["theta"] for x in cur]), np.array([x["K"] for x in cur]))
def proj(th, X):   # q [X]_4 with the zero-mean-flux condition carried by the liquid density (X = J - K Gamma)
    f = ext(th, X); return q * (amp4(f) - avg(f) / avg(K) * amp4(K))
src = sys.argv[1]
files = {"drop": glob.glob(f"{src}/drop_*.npz"),
         "bubble": glob.glob(f"{src}/bubble_*.npz")}
out = {}
AS, TMIN = (16.0, 20.0, 24.0), (4.0, 5.0, 6.0)
for kind, fl in files.items():
    data = {}
    for f in fl:
        if not Path(f).exists():
            continue
        deg = float(re.findall(r"_([\d.]+)\.npz", f)[0]); z = np.load(f)
        L = float(z["z"].max() - z["z"].min() + (z["z"][1] - z["z"][0]))
        data[deg] = {a: extract(z, L, np.radians(deg), a, 56.0) for a in AS}
    degs = sorted(data)
    if len([d for d in degs if d >= 6]) < 4:
        print(kind, "only", degs); continue
    sgn = 1.0 if kind == "drop" else -1.0
    print(f"{kind}: angles {degs}")
    for d in degs:
        print(f"   {d:6.2f}  " + "  ".join(f"a{a:.0f}: G {data[d][a]['Gamma']:+.3f} X_l {data[d][a]['X_l']:+.3f} X_v {data[d][a]['X_v']:+.3f}" for a in AS))
    res = []
    for tmin in TMIN:
        for a in AS:
            dd = [d for d in degs if d >= tmin]; th = np.radians(dd)
            bl = sgn * proj(th, np.array([data[d][a]["X_l"] for d in dd])); bv = sgn * proj(th, np.array([data[d][a]["X_v"] for d in dd]))
            res.append(dict(tmin=tmin, a=a, b_l=bl, b_v=bv, common=0.5 * (bl + bv)))
            print(f"   theta_min {tmin:.0f} a {a:.0f}: b_l {bl:+.3f} b_v {bv:+.3f} common {0.5 * (bl + bv):+.3f}")
    ref = [r for r in res if r["tmin"] == 5.0 and r["a"] == 20.0][0]
    rng = lambda k: [min(r[k] for r in res), max(r[k] for r in res)]  # noqa: E731
    print(f"   {kind} central (5 deg, a 20): common {ref['common']:+.3f} [{rng('common')[0]:+.3f}, {rng('common')[1]:+.3f}]  "
          f"b_l {ref['b_l']:+.3f} b_v {ref['b_v']:+.3f}")
    out[kind] = dict(rows=[dict(deg=d, **{f"a{a:.0f}": {k: float(v) for k, v in data[d][a].items()} for a in AS}) for d in degs],
                     results=res, central=ref, range={k: rng(k) for k in ("b_l", "b_v", "common")})
dc = json.load(open(D / "r2_deformation_corrected_0.25.json"))
for kind in ("drop", "bubble"):
    print(f"data {kind}: common {dc[f'{kind} common']['free_a']:+.3f} (a free) {dc[f'{kind} common']['a0']:+.3f} (a = 0); "
          f"liquid {dc[f'{kind} liquid']['b']:+.3f}/{dc[f'{kind} liquid']['b_a0']:+.3f}, vapour {dc[f'{kind} vapour']['b']:+.3f}/{dc[f'{kind} vapour']['b_a0']:+.3f}")
json.dump(out, open(D / "inner2_scan_final_0.25.json", "w"), indent=1)
