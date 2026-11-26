"""Size-independent fourfold flux from the angular flux profiles (theory/flux_profile.py), compared with the
Stokes-fit flux of the large drops (data/closure/bigbox2_summary.json) and the flat-interface prediction.

Pointwise extrapolation in 1/R (R = 40, 60) on circles 3 lattice units inside (liquid) and outside (vapor)
the interface. The liquid-side circle conserves mass to 4e-5 (mean flux), the vapor-side one only to
1-2.5e-4, so the liquid side is the reference. Writes data/closure/flux_profile_summary.json."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
big = {round(d["Lambda"], 3): d for d in json.load(open(ROOT / "data/closure/bigbox2_summary.json"))}
nu, sig = 1 / 6, 0.059
out = []
print("Lambda  pred   liquid  vapor  (mean liq, vap) | Stokes lin, quad | B: meas lin, quad; -nu m_liq/sigma; pred   [x1e4]")
for lam in ("0.125", "0.1667", "0.25", "0.35"):
    D = json.load(open(ROOT / f"data/closure/flux_profile_{lam}.json"))
    t = np.array(D["theta"])
    p40, p60, pr = np.array(D["m40"]), np.array(D["m60"]), np.array(D["pred"])
    m0 = (60 * p60 - 40 * p40) / 20  # pointwise m = m0 + m1/R (nominal radii; R_eq differs by < 1 %)
    amp = lambda v: 2 * np.trapezoid(v * np.cos(4 * t), t) / (np.pi / 4)  # noqa: E731
    mean = lambda v: np.trapezoid(v, t) / (np.pi / 4)  # noqa: E731
    b = big[round(float(lam), 3)]
    row = dict(Lambda=float(lam), m4_pred=amp(pr), m4_liquid=amp(m0[0]), m4_vapor=amp(m0[2]), mean_liquid=mean(m0[0]),
               mean_vapor=mean(m0[2]), m4_stokes_lin=b["m0_lin"], m4_stokes_quad=b["m0_quad"], B_lin=b["B_lin"],
               B_quad=b["B_quad"], B_from_liquid_flux=-nu * amp(m0[0]) / sig, B_flux_pred=b["B_flux_pred"])
    out.append(row)
    s = 1e4
    print(f"{float(lam):.4f}  {row['m4_pred']*s:+.2f}  {row['m4_liquid']*s:+.2f}  {row['m4_vapor']*s:+.2f}  ({row['mean_liquid']*s:+.2f}, {row['mean_vapor']*s:+.2f})"
          f" | {b['m0_lin']*s:+.2f} {b['m0_quad']*s:+.2f} | {b['B_lin']*s:+.1f} {b['B_quad']*s:+.1f}; {row['B_from_liquid_flux']*s:+.1f}; {b['B_flux_pred']*s:+.1f}")


def zero(key):
    x = np.array([r["Lambda"] for r in out])
    y = np.array([r[key] for r in out])
    i = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0][0]
    return float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


zs = {k: zero(k) for k in ("m4_pred", "m4_liquid", "m4_stokes_lin", "m4_stokes_quad", "B_lin", "B_quad")}
print("zeros in Lambda:", {k: round(v, 4) for k, v in zs.items()})
x = np.array([r["m4_pred"] for r in out])
for k in ("m4_liquid", "m4_stokes_lin", "m4_stokes_quad"):
    s_, b_ = np.polyfit(x, [r[k] for r in out], 1)
    print(f"{k} = {s_:.3f} pred {b_*1e4:+.2f}e-4")
json.dump(dict(rows=out, zeros=zs), open(ROOT / "data/closure/flux_profile_summary.json", "w"), indent=1)
