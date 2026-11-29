"""A without a Stokes vapour (notes part 17/18). Fixed-circle layer conditions + Stokes liquid (liquid_identity.py):
    a4 = (4 N_v - S_v)/(60 sigma) - nu m_l/(2 sigma) - Z4/(sigma R),
N_v = R Sigma_rr,v (cos 4theta amplitude), S_v = R Sigma_rt,v (sin 4theta), the vapour's full momentum-flux stress
Sigma = -p I + rho nu (grad u + grad u^T) - rho u u, measured on rings in the vapour and extrapolated to r = R.
The same ring measurement in the liquid is compared with the liquid's Stokes stresses as a check.
Usage: vapour_direct.py DIR LAMBDA [LAMBDA...]  -> data/closure/vapour_direct.json"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import an  # noqa: E402
from interface_stress import conditions  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
G = -5.5; NU = 1 / 6; SIG = 0.059
TH = 2 * np.pi * np.arange(720) / 720
CT, ST = np.cos(TH), np.sin(TH)
def grad(f):
    return (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / 2, (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / 2
def amp4(th):
    def z4(Z):  # Z4 from the continuous-state layer moment
        t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([Z[::-1], Z, Z[::-1]]); o = np.argsort(t)
        g = np.linspace(0, np.pi / 4, 4001); return 2 * np.trapezoid(np.interp(g, t[o], w[o]) * np.cos(4 * g), g) / (np.pi / 4)
    return z4
def rings(path, L, ds):
    a = an.load(str(path), L); rho, ux, uy = a[0], a[1], a[2]
    m = an.measure(rho); c, R = np.array(m["centre"]), m["Req"]
    p = rho / 3 + G * (1 - np.exp(-rho)) ** 2 / 6
    uxx, uxy = grad(ux); uyx, uyy = grad(uy); mu = rho * NU
    Sxx = -p + 2 * mu * uxx - rho * ux * ux; Syy = -p + 2 * mu * uyy - rho * uy * uy; Sxy = mu * (uxy + uyx) - rho * ux * uy
    N, S = [], []
    for d in ds:
        r = R + d; yy, xx = c[0] + r * ST, c[1] + r * CT
        f = lambda F: map_coordinates(F, [yy, xx], order=1, mode="grid-wrap")  # noqa: E731
        sxx, syy, sxy = f(Sxx), f(Syy), f(Sxy)
        srr = sxx * CT**2 + 2 * sxy * CT * ST + syy * ST**2
        srt = (syy - sxx) * CT * ST + sxy * (CT**2 - ST**2)
        N.append(r * 2 * np.mean(srr * np.cos(4 * TH))); S.append(r * 2 * np.mean(srt * np.sin(4 * TH)))
    return R, m["a4"], np.array(N), np.array(S)
def extrap(ds, y, lo, hi, deg):
    s = (np.abs(ds) >= lo) & (np.abs(ds) <= hi); return np.polyval(np.polyfit(ds[s], y[s], deg), 0.0)
d, lams = Path(sys.argv[1]), sys.argv[2:]
dv = np.arange(3, 18.01, 0.5); dl = -dv
CH = {"v5-15q": (5, 15, 2), "v5-12l": (5, 12, 1), "v4-10l": (4, 10, 1), "v6-18q": (6, 18, 2)}
out = []
for lam in lams:
    CM = json.load(open(ROOT / f"data/closure/cmoment_{lam}.json"))["rows"]
    th = np.array([x["theta"] for x in CM]); Z4 = amp4(th)(np.array([x["M"] for x in CM]))
    res = dict(Lambda=float(lam), Z4=Z4, rows=[])
    for Rt in (20, 30, 40, 60):
        acc = []
        for k in range(4):
            f = d / f"ob_L{8 * Rt}_R{Rt}_k{k}_{lam}.bin"
            R, a4, Nv, Sv = rings(f, 8 * Rt, dv)
            _, _, Nl, Sl = rings(f, 8 * Rt, dl)
            st = conditions(str(f), 8 * Rt, sigma=SIG)
            row = dict(R=R, a4=a4, m_l=st["m_l"], m_v=st["m_v"], Nl_stokes=R * st["srr_l"], Sl_stokes=R * st["srt_l"],
                       Nv_stokes=R * st["srr_v"], Sv_stokes=R * st["srt_v"])
            for key, (lo, hi, deg) in CH.items():
                row["Nv_" + key] = extrap(dv, Nv, lo, hi, deg); row["Sv_" + key] = extrap(dv, Sv, lo, hi, deg)
                row["Nl_" + key] = extrap(dl, Nl, lo, hi, deg); row["Sl_" + key] = extrap(dl, Sl, lo, hi, deg)
            acc.append(row)
        mean = {k2: float(np.mean([x[k2] for x in acc])) for k2 in acc[0]}
        R = mean["R"]
        lay = -Z4 / (SIG * R); liq = -NU * mean["m_l"] / (2 * SIG)
        mean["pred_stokes_both"] = (4 * (mean["Nv_stokes"] - mean["Nl_stokes"]) - (mean["Sv_stokes"] - mean["Sl_stokes"])) / (60 * SIG) + lay
        for key in CH:
            mean["pred_" + key] = (4 * mean["Nv_" + key] - mean["Sv_" + key]) / (60 * SIG) + liq + lay
            mean["pred_rings_" + key] = (4 * (mean["Nv_" + key] - mean["Nl_" + key]) - (mean["Sv_" + key] - mean["Sl_" + key])) / (60 * SIG) + lay
        res["rows"].append(mean)
        print(f"Lambda {lam} R {R:.1f}: a4 {mean['a4']:+.5f} | identity: Stokes both {mean['pred_stokes_both']:+.5f}; "
              + " ".join(f"{k}: {mean['pred_' + k]:+.5f}" for k in CH)
              + f" | all-rings {mean['pred_rings_v5-15q']:+.5f} | liquid check N {mean['Nl_v5-15q']:+.5f} vs Stokes {mean['Nl_stokes']:+.5f}, "
              f"S {mean['Sl_v5-15q']:+.5f} vs {mean['Sl_stokes']:+.5f} | vapour N {mean['Nv_v5-15q']:+.5f} (Stokes {mean['Nv_stokes']:+.5f}) "
              f"S {mean['Sv_v5-15q']:+.5f} ({mean['Sv_stokes']:+.5f})", flush=True)
    out.append(res)
p = ROOT / "data/closure/vapour_direct.json"
old = {round(x["Lambda"], 4): x for x in json.load(open(p))} if p.exists() else {}
for x in out: old[round(x["Lambda"], 4)] = x
json.dump(sorted(old.values(), key=lambda x: x["Lambda"]), open(p, "w"), indent=1)
