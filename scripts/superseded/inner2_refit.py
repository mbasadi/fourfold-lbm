"""Re-extraction of the second-order intercepts from saved profiles (inner2.py SAVE) with fit ranges up to 32 lu (the
source window is flat to 34 lu, phi untapered to 48 lu): liquid density intercept Gamma2 (polynomial of degree d over
[a, b] lu on the liquid side) and matched side fluxes Jc = Jn2 + 2 int_0^phi S_fit (S_mass fitted with degree ds over
[a, b], Jc averaged over [a, b]). The zero matched-flux condition of the solve fixes mean(Jc_l, Jc_v) over 10-26 lu with
quadratic 8-30 fits; a different extraction shifts both Jc by the same amount, which the zero-mean-flux projection
removes from b_l and b_v alike except through that common shift, so the shift is subtracted: Jc_side -> Jc_side -
mean(Jc_l, Jc_v).
Usage: inner2_refit.py <prefix> <kind drop|bubble> -> data/closure/inner2_refit_<kind>_0.25.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
pref, kind = sys.argv[1], sys.argv[2]; L = 192.0; q = 0.5; sgn = 1.0 if kind == "drop" else -1.0
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def ext(th, v):
    th = np.r_[0.0, th]; v = np.r_[v[0], v]
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
cur = json.load(open(D / "curved_0.25.json"))["rows"]; K = ext(np.array([x["theta"] for x in cur]), np.array([x["K"] for x in cur]))
schemes = {"cubic 8-26 (as run)": (8, 26, 3, 8, 30, 2, 10, 26), "cubic 12-32": (12, 32, 3, 12, 32, 3, 12, 32),
           "quadratic 14-32": (14, 32, 2, 14, 32, 2, 14, 32), "linear 16-32": (16, 32, 1, 16, 32, 1, 16, 32),
           "cubic 16-32": (16, 32, 3, 16, 32, 3, 16, 32), "quadratic 10-32": (10, 32, 2, 10, 32, 2, 10, 32)}
files = sorted(glob.glob(pref + "*.npz"), key=lambda s: float(re.findall(r"_([\d.]+)\.npz", s)[0]))
out = {}
for name, (a, b, d, sa, sb, ds, ja, jb) in schemes.items():
    th, G, Jl, Jv = [], [], [], []
    for f in files:
        deg = float(re.findall(r"_([\d.]+)\.npz", f)[0])
        if deg < 4:
            continue
        z = np.load(f); zz = ((z["z"] + L / 2) % L) - L / 2; n = len(zz)
        sel = (zz < -a) & (zz > -b); G.append(np.polynomial.polynomial.polyfit(zz[sel], z["r2"][sel], d)[0])
        Jn = z["nh"] @ z["J2"]; Sm = z["S2"][:n]; jc = []
        for side in (-1, 1):
            sf = (side * zz > sa) & (side * zz < sb); c = np.polyfit(zz[sf], Sm[sf], ds)
            P = np.polyval(np.polyint(c), zz); sj = (side * zz > ja) & (side * zz < jb)
            jc.append((Jn + 2 * P)[sj].mean())
        m = 0.5 * (jc[0] + jc[1]); Jl.append(jc[0] - m); Jv.append(jc[1] - m); th.append(np.radians(deg))
    th, G, Jl, Jv = map(np.array, (th, G, Jl, Jv))
    common = sgn * (-q * kin(K, ext(th, G)))
    bl = common + sgn * q * amp4(ext(th, Jl)); bv = common + sgn * q * amp4(ext(th, Jv))
    out[name] = dict(theta=th.tolist(), Gamma2=G.tolist(), Jc_l=Jl.tolist(), Jc_v=Jv.tolist(), b_l=bl, b_v=bv, common=common)
    print(f"{kind:6s} {name:20s}: b_l {bl:+.3f}  b_v {bv:+.3f}  common {common:+.3f}  l-v {bl - bv:+.3f}   Gamma2 {np.round(G, 2)}")
json.dump(out, open(D / f"inner2_refit_{kind}_0.25.json", "w"), indent=1)
