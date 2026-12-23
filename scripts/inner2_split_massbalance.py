"""Side split of the R^-2 flux from mass conservation (Lambda 1/4).

Exact identity (steady state, polar coordinates): d(r J_r)/dr = -d(J_theta)/dtheta. Integrated across the interface
layer, with each bulk continued to the reference radius R,
    R (J_l - J_v)(R) = dQ/dtheta,   Q = int (J_theta - bulk continuation) dr   (excess tangential mass flux).
With Q = Q0 + Q1/R: the first-order split is Q0', the second-order split Q1'. Q is odd under the mirror symmetries of
the lattice, so Q(0) = Q(pi/4) = 0. Hence the integral of the split over the near-axis wedge 0 < theta < theta_min,
where the flat-state expansion fails, equals Q1(theta_min): mass conservation fixes that wedge's contribution, and
its cos 4theta projection follows to within 1 - cos 4theta_min (3% at 5 deg).

Per angle the second-order solve satisfies the identity (Jc_l - Jc_v = dA1/dtheta, A1 = int (t.J1 - bulk fit) dphi of
the first-order fields, checked below). The scan analysis (inner2_scan_final.py) instead held the split at its
theta_min value inside the wedge; that missed most of the wedge's integral. Here:
    split = q [dA1/dtheta]_4 with A1 linear from 0 on the axis to A1(theta_min),
    b_l, b_v = common +- split/2, common from inner2_scan_final (unchanged), bubbles' sign flipped (code frame).
Bulk continuation of t.J1: liquid cubic, vapour {1, phi, phi^2, E, phi E} (E = exp(u_n phi/nu), as for the flux) or a
cubic; fits from a = 16-24 lu to 56 lu.
-> data/closure/inner2_split_massbalance_0.25.json"""
import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/closure"; P = D / "inner2_scan"; JD = P / "aws_json"
q, nu = 0.5, 1 / 6
g = np.linspace(0, np.pi / 4, 4001)
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731


def ext_odd(th, v):
    th = np.r_[0.0, th, np.pi / 4]; v = np.r_[0.0, v, 0.0]
    return np.interp(g, th, v)


def excess(z, f, a, b, vb):
    L = z["z"].max() - z["z"].min() + (z["z"][1] - z["z"][0]); zz = ((z["z"] + L / 2) % L) - L / 2; o = np.argsort(zz)
    zz = zz[o]; f = f[o]; h = zz[1] - zz[0]
    sel = (zz > 20) & (zz < 40)
    al = q * np.median((z["nh"] @ z["J0"])[o][sel]) / np.median(z["r0"][o][sel]) / nu
    sl = (zz < -a) & (zz > -b); sv = (zz > a) & (zz < b)
    pl = np.polyfit(zz[sl], f[sl], 3)
    basis = (lambda y: np.c_[np.ones_like(y), y, y**2, np.exp(al * y), y * np.exp(al * y)]) if vb == "oseen" else \
            (lambda y: np.c_[np.ones_like(y), y, y**2, y**3])
    cv = np.linalg.lstsq(basis(zz[sv]), f[sv], rcond=None)[0]
    m = np.abs(zz) < a
    ext = np.where(zz[m] < 0, np.polyval(pl, zz[m]), basis(zz[m]) @ cv)
    return float(np.sum(f[m] - ext) * h)


def jc(kind, deg):
    """Jc_l - Jc_v of the profile used for this angle (AWS, shard C or local run)."""
    loc = {12.5: "local_b12_6e-3", 15.5: "local_b15_6e-3", 17.07: "local_b17_6e-3", 33.07: "local_b33.07", 41.07: "local_b41.07"}
    if kind == "bubble" and deg in loc:
        names = [loc[deg]]
    elif kind == "bubble" and deg == 21.0:
        names = ["C_bubble_21.0_h1e-2"]
    else:
        names = [f"{kind}_{deg:g}" if deg != int(deg) else f"{kind}_{deg:.1f}", f"C_{kind}_{deg:.1f}_h6e-3"]
    for n in names:
        f = JD / f"{n}.json"
        if f.exists():
            d = json.loads(f.read_text().strip().splitlines()[-1]); return d["Jc_l"] - d["Jc_v"]
    return None


scan = json.load(open(D / "inner2_scan_final_0.25.json"))
dc = json.load(open(D / "r2_deformation_corrected_0.25.json"))
out = {}
for kind in ("drop", "bubble"):
    files = sorted(glob.glob(str(P / f"{kind}_*.npz")), key=lambda s: float(re.findall(r"_([\d.]+)\.npz", s)[0]))
    prof = [(float(re.findall(r"_([\d.]+)\.npz", f)[0]), np.load(f)) for f in files]
    sgn = 1.0 if kind == "drop" else -1.0
    common = scan[kind]["central"]["common"]; crange = scan[kind]["range"]["common"]
    # identity check per angle (central extraction)
    t = np.radians([d for d, _ in prof if d >= 5]); A = np.array([excess(z, z["th"] @ z["J1"], 20, 56, "oseen") for d, z in prof if d >= 5])
    dA = np.interp(t, g, np.gradient(ext_odd(t, A), g))
    chk = [(float(np.degrees(ti)), float(Ai), float(di), jc(kind, round(float(np.degrees(ti)), 2))) for ti, Ai, di in zip(t, A, dA)]
    print(f"{kind}: per-angle check  theta  A1  dA1/dtheta  Jc_l-Jc_v")
    for c in chk:
        print(f"   {c[0]:6.2f} {c[1]:+7.3f} {c[2]:+8.3f} {c[3] if c[3] is None else round(c[3], 3)}")
    res = []
    for tmin in (4.0, 5.0, 6.0):
        for a in (16, 20, 24):
            for vb in ("oseen", "poly"):
                sel = [(d, z) for d, z in prof if d >= tmin]
                if not sel or sel[0][0] > tmin + 0.5:
                    continue
                tt = np.radians([d for d, _ in sel]); AA = np.array([excess(z, z["th"] @ z["J1"], a, 56, vb) for _, z in sel])
                split = sgn * q * amp4(np.gradient(ext_odd(tt, AA), g))
                res.append(dict(tmin=tmin, a=a, basis=vb, split=split, b_l=common + split / 2, b_v=common - split / 2))
    cen = [r for r in res if r["tmin"] == 5.0 and r["a"] == 20 and r["basis"] == "oseen"][0]
    rng = {k: [min(r[k] for r in res), max(r[k] for r in res)] for k in ("split", "b_l", "b_v")}
    # side ranges also carry the common part's range
    rng["b_l"] = [rng["b_l"][0] + crange[0] - common, rng["b_l"][1] + crange[1] - common]
    rng["b_v"] = [rng["b_v"][0] + crange[0] - common, rng["b_v"][1] + crange[1] - common]
    data = {s: (dc[f"{kind} {s}"]["b"], dc[f"{kind} {s}"]["b_a0"]) for s in ("liquid", "vapour")}
    held = scan[kind]["central"]["b_l"] - scan[kind]["central"]["b_v"]
    print(f"{kind}: split (liquid - vapour) {cen['split']:+.3f} [{rng['split'][0]:+.3f}, {rng['split'][1]:+.3f}] "
          f"(held in the wedge: {held:+.3f}); data {data['liquid'][0] - data['vapour'][0]:+.3f} / {data['liquid'][1] - data['vapour'][1]:+.3f}")
    print(f"   liquid {cen['b_l']:+.3f} [{rng['b_l'][0]:+.3f}, {rng['b_l'][1]:+.3f}]  data {data['liquid'][0]:+.3f} / {data['liquid'][1]:+.3f}")
    print(f"   vapour {cen['b_v']:+.3f} [{rng['b_v'][0]:+.3f}, {rng['b_v'][1]:+.3f}]  data {data['vapour'][0]:+.3f} / {data['vapour'][1]:+.3f}")
    out[kind] = dict(check=chk, results=res, central=cen, range=rng, common=common, split_held=held, data=data)
json.dump(out, open(D / "inner2_split_massbalance_0.25.json", "w"), indent=1)
