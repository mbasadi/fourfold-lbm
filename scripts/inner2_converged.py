"""Converged extraction of the second-order intercepts from saved long-slab profiles (inner2.py with LSLAB=288, WIN=60,
DTH=6e-3, FAM3=1, OSEEN=1, SAVE). Per angle and window [a, b] (lu from the interface):
  liquid:  Gamma = intercept of a cubic fit of the density; Jc_l = mean of Jn + 2 int_0^phi S_fit, S_mass fitted with a
           cubic (the bulk mass balance dJn/dphi = -2 S_mass is exact);
  vapour:  Jc_v likewise, with S_mass fitted on {1, phi, phi^2, E, phi E}, E = exp(u_n phi / nu), u_n = q J0n / rho_v the
           order-one normal velocity (advection-diffusion of the vapour on the scale nu / |u_n| = 30-200 lu).
X_side = Jc_side - K Gamma does not depend on the zero-flux condition of the solve; b_side = q[X_side]_4 projected with
zero mean flux (drops), and -(same) in code quantities for bubbles.
Usage: inner2_converged.py <glob> [a b] -> prints per-angle values"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
pat = sys.argv[1]; a, b = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (16.0, 48.0)
q, nu = 0.5, 1 / 6
cur = json.load(open(D / "curved_0.25.json"))["rows"]; thc = np.array([x["theta"] for x in cur]); Kc = np.array([x["K"] for x in cur])

def extract(z, L, deg, a, b):
    zz = ((z["z"] + L / 2) % L) - L / 2; n = len(zz)
    Jn = z["nh"] @ z["J2"]; Sm = z["S2"][:n]
    sl = (zz < -a) & (zz > -b); sv = (zz > a) & (zz < b)
    G = np.polynomial.polynomial.polyfit(zz[sl], z["r2"][sl], 3)[0]
    c = np.polyfit(zz[sl], Sm[sl], 3); Jl = (Jn + 2 * np.polyval(np.polyint(c), zz))[sl].mean()
    rv = np.median(z["r0"][(zz > 20) & (zz < 40)]); J0n = np.median((z["nh"] @ z["J0"])[(zz > 20) & (zz < 40)]); al = q * J0n / rv / nu
    x = zz[sv]; E = np.exp(al * x)
    X = np.c_[np.ones_like(x), x, x**2, E, x * E]; cc = np.linalg.lstsq(X, Sm[sv], rcond=None)[0]
    Ei = (E - 1) / al; xEi = x * E / al - (E - 1) / al**2
    P = np.c_[x, x**2 / 2, x**3 / 3, Ei, xEi] @ cc
    Jv = (Jn[sv] + 2 * P).mean()
    K = float(np.interp(deg, thc, Kc))
    return dict(Gamma=G, Jc_l=Jl, Jc_v=Jv, X_l=Jl - K * G, X_v=Jv - K * G, K=K, l_vap=1 / al)

if __name__ == "__main__":
    for f in sorted(glob.glob(pat), key=lambda s: float(re.findall(r"_([\d.]+)\.npz", s)[0])):
        deg = np.radians(float(re.findall(r"_([\d.]+)\.npz", f)[0]))
        z = np.load(f); L = float(z["z"].max() - z["z"].min() + (z["z"][1] - z["z"][0]))
        for (lo, hi) in ((a, b), (16, 48), (20, 56), (16, 56)):
            r = extract(z, L, deg, lo, hi)
            print(f"{Path(f).name} L {L:.0f} [{lo:.0f},{hi:.0f}]: Gamma {r['Gamma']:+.3f} Jc_l {r['Jc_l']:+.3f} Jc_v {r['Jc_v']:+.3f} "
                  f"X_l {r['X_l']:+.3f} X_v {r['X_v']:+.3f} (l_vap {r['l_vap']:+.0f})")
