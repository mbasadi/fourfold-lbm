"""How far is the vapour of the large drops from Stokes flow, and what does that do to the shape identity?
For each Lambda and R (four initial radii each), in the vapour annulus 6-15 lattice units outside the equimolar radius:
  (i)  inertial ratio: fourfold amplitude of rho (u.grad)u against that of the viscous force div(rho nu (grad u + grad u^T)),
       radial (cos 4theta) and tangential (sin 4theta) components, averaged over the annulus;
  (ii) Reynolds number Re_v = |u_r,4(R)| R / nu of the vapour (fourfold normal velocity from the Stokes fit);
  (iii) Stokes error of the jump: the full vapour momentum-flux stress Sigma = -p I + rho nu(grad u + grad u^T) - rho u u
       (fourfold R Sigma_rr and R Sigma_rt on rings) minus the stress of the mode-4 Stokes fit used in the paper (plus the
       harmonic static pressure the fit carries), averaged over rings 6-15 and extrapolated linearly to r = R. Through the
       vapour form of the identity, a4 = (4 N_v - S_v)/(60 sigma) - nu m_l/(2 sigma) - Z4/(sigma R), the error of a4 from
       treating the vapour as Stokes is d_a4 = (4 dN - dS)/(60 sigma).
Usage: inertia_scan.py DIR  -> data/closure/inertia_scan.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import an  # noqa: E402
from interface_stress import analyse, fit_phase, at  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G, NU, SIG = -5.5, 1 / 6, 0.0636
TH = 2 * np.pi * np.arange(720) / 720
CT, ST = np.cos(TH), np.sin(TH)
DS = np.arange(6, 15.01, 0.5)


def grad(f):
    return (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / 2, (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / 2


def one(path, L):
    a = an.load(str(path), L); rho, ux, uy = a[0], a[1], a[2]
    m = an.measure(rho); c, R = np.array(m["centre"]), m["Req"]
    p = rho / 3 + G * (1 - np.exp(-rho)) ** 2 / 6
    uxx, uxy = grad(ux); uyx, uyy = grad(uy); mu = rho * NU
    inx = rho * (ux * uxx + uy * uxy); iny = rho * (ux * uyx + uy * uyy)
    sxx, syy, sxy = 2 * mu * uxx, 2 * mu * uyy, mu * (uxy + uyx)
    vx = grad(sxx)[0] + grad(sxy)[1]; vy = grad(sxy)[0] + grad(syy)[1]
    Sxx = -p + sxx - rho * ux * ux; Syy = -p + syy - rho * uy * uy; Sxy = sxy - rho * ux * uy
    rows = []
    for d in DS:
        r = R + d; yy, xx = c[0] + r * ST, c[1] + r * CT
        f = lambda F: map_coordinates(F, [yy, xx], order=1, mode="grid-wrap")  # noqa: E731
        def rt(Fx, Fy):
            fx, fy = f(Fx), f(Fy)
            return 2 * np.mean((fx * CT + fy * ST) * np.cos(4 * TH)), 2 * np.mean((-fx * ST + fy * CT) * np.sin(4 * TH))
        ir, it = rt(inx, iny); vr, vt = rt(vx, vy)
        a_, b_, s_ = f(Sxx), f(Syy), f(Sxy)
        srr = a_ * CT**2 + 2 * s_ * CT * ST + b_ * ST**2
        srt = (b_ - a_) * CT * ST + s_ * (CT**2 - ST**2)
        rows.append((r, ir, it, vr, vt, r * 2 * np.mean(srr * np.cos(4 * TH)), r * 2 * np.mean(srt * np.sin(4 * TH))))
    rows = np.array(rows)
    # Stokes fit of the vapour, exactly as in the paper (window 5-14)
    _, t = analyse(str(path), L, G)
    r_, rh, p4, jr4, ut4 = t[:, 0], t[:, 1], t[:, 3], t[:, 4], t[:, 5]
    sel = (r_ >= R + 5) & (r_ <= R + 14); rv = rh[sel].mean(); muv = rv * NU
    cf, _ = fit_phase(r_[sel], jr4[sel] / rh[sel], ut4[sel], (-4, -2))
    Pfit = at(cf, (-4, -2), r_[sel], muv, 2)
    pc = np.linalg.lstsq(np.vstack([r_[sel] ** -4]).T, p4[sel] - Pfit, rcond=None)[0][0]
    rr = rows[:, 0]
    Nst = rr * (at(cf, (-4, -2), rr, muv, 3) - pc * rr ** -4)
    Sst = rr * at(cf, (-4, -2), rr, muv, 4)
    dN, dS = rows[:, 5] - Nst, rows[:, 6] - Sst
    dN0 = np.polyval(np.polyfit(rr - R, dN, 1), 0.0); dS0 = np.polyval(np.polyfit(rr - R, dS, 1), 0.0)
    ur4 = at(cf, (-4, -2), R, muv, 0)
    return dict(R=R, ratio_r=float(np.mean(np.abs(rows[:, 1])) / np.mean(np.abs(rows[:, 3]))),
                ratio_t=float(np.mean(np.abs(rows[:, 2])) / np.mean(np.abs(rows[:, 4]))),
                Re_v=float(abs(ur4) * R / NU), dN_mean=float(dN.mean()), dS_mean=float(dS.mean()), dN0=float(dN0), dS0=float(dS0),
                N_stokes_R=float(R * (at(cf, (-4, -2), R, muv, 3) - pc * R ** -4)))


if __name__ == "__main__":
    d = Path(sys.argv[1]); out = []
    for lam in ("0.125", "0.1667", "0.25", "0.35"):
        for Rt in (20, 30, 40, 60):
            acc = [one(d / f"ob_L{8 * Rt}_R{Rt}_k{k}_{lam}.bin", 8 * Rt) for k in range(4)]
            mean = {k: float(np.mean([x[k] for x in acc])) for k in acc[0]}
            mean["Lambda"] = float(lam)
            mean["da4_mean"] = (4 * mean["dN_mean"] - mean["dS_mean"]) / (60 * SIG)
            mean["da4_R"] = (4 * mean["dN0"] - mean["dS0"]) / (60 * SIG)
            out.append(mean)
            print(f"Lambda {lam:6s} R {mean['R']:5.1f}: inertia/viscous radial {mean['ratio_r']:.2f} tangential {mean['ratio_t']:.2f}; "
                  f"Re_v {mean['Re_v']:.2f}; d(R Sigma) N {mean['dN_mean']:+.1e} S {mean['dS_mean']:+.1e} (at R: {mean['dN0']:+.1e}, {mean['dS0']:+.1e}); "
                  f"d a4 {mean['da4_mean']:+.1e} (at R {mean['da4_R']:+.1e})", flush=True)
    json.dump(out, open(ROOT / "data/closure/inertia_scan.json", "w"), indent=1)
