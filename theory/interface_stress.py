"""Effective interface conditions of the fourfold mode of a steady 2D drop.

Bulk fields of each phase are fitted with mode-4 Stokes solutions (stream function
f = A r^4 + B r^6 inside, C r^-4 + D r^-2 outside; psi = f sin 4theta), jointly on u_r and u_theta,
and the pressure amplitude is fitted with its Stokes form. Extrapolated to the equimolar radius R,
they give the bulk jumps of normal and shear stress (mode 4). Integrating the polar
momentum equations (symmetric stress Sigma, steady, inertia neglected) across the interface layer
gives, to O(1/R), with the layer excesses T(theta) = e(Sigma_tt) = sigma + T4 cos 4theta (line stress)
and P(theta) = e(Sigma_rt) = P4 sin 4theta (excess shear):
    normal:      [Sigma_rr] = (sigma 15 a4 + T4 - 4 P4)/R   (cos 4theta amplitude J4)
    tangential:  [Sigma_rt] = (4 T4 - 2 P4)/R               (sin 4theta amplitude K4)
so with X = R J4 - 15 sigma a4 and Y = R K4:  T4 = (2Y - X)/7,  P4 = (Y - 4X)/14, and
    a4 = (R J4 - T4 + 4 P4) / (15 sigma). Viscous stress of the LBM:
rho nu (grad u + grad u^T).
"""
import os


import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drop_diagnostics import analyse  # noqa: E402
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles

N = 4
_r, _mu = sp.symbols("r mu", positive=True)


def _basis(power):
    """U, V, P, srr, srt amplitudes (cos, sin, cos, cos, sin) for f = r^power (mode 4)."""
    f = _r**power
    U = N * f / _r
    V = -sp.diff(f, _r)
    # pressure from the theta momentum equation (Stokes, incompressible)
    th = sp.symbols("theta")
    ur, ut = U * sp.cos(N * th), V * sp.sin(N * th)
    lap = lambda g: sp.diff(g, _r, 2) + sp.diff(g, _r) / _r + sp.diff(g, th, 2) / _r**2  # noqa: E731
    Lt = lap(ut) - ut / _r**2 + 2 * sp.diff(ur, th) / _r**2
    P = sp.simplify(-_r * _mu * (Lt / sp.sin(N * th)) / N)
    srr = -P + 2 * _mu * sp.diff(U, _r)
    srt = _mu * (_r * sp.diff(V / _r, _r) - N * U / _r)
    return [sp.lambdify((_r, _mu), sp.simplify(e)) for e in (U, V, P, srr, srt)]


BASIS = {k: _basis(k) for k in (4, 6, -4, -2)}


def fit_phase(r, U, V, powers):
    """Least squares for the two Stokes constants from u_r and u_theta amplitudes."""
    X = np.vstack(
        [np.column_stack([BASIS[k][0](r, 1.0) for k in powers]),
         np.column_stack([BASIS[k][1](r, 1.0) for k in powers])]
    )
    y = np.concatenate([U, V])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    rel = np.linalg.norm(X @ c - y) / np.linalg.norm(y)
    return c, rel


def at(c, powers, R, mu, which):
    return sum(ci * BASIS[k][which](R, mu) for ci, k in zip(c, powers))


def conditions(path, L, taup=1.0, sigma=0.059, win=(5, 14), G=-5.5):
    m, t = analyse(path, L, G)
    R = m["Req"]
    r, rho, p4, jr4, ut4 = t[:, 0], t[:, 1], t[:, 3], t[:, 4], t[:, 5]
    nu = (taup - 0.5) / 3
    liq = (r >= 4) & (r <= R - win[0])
    vap = (r >= R + win[0]) & (r <= R + win[1])
    rl, rv = rho[liq].mean(), rho[vap].mean()
    out = {"R": R, "a4": m["a4"], "a4_eq": m["a4_eq"], "rho_l": rl, "rho_v": rv}
    for name, sel, powers, rb in (("l", liq, (4, 6), rl), ("v", vap, (-4, -2), rv)):
        c, rel = fit_phase(r[sel], jr4[sel] / rho[sel], ut4[sel], powers)
        mu = rb * nu
        out[f"m_{name}"] = rb * at(c, powers, R, mu, 0)
        out[f"ut_{name}"] = at(c, powers, R, mu, 1)
        out[f"srr_{name}"] = at(c, powers, R, mu, 3)
        out[f"srt_{name}"] = at(c, powers, R, mu, 4)
        # measured pressure amplitude vs the Stokes pressure of the fitted flow
        Pfit = at(c, powers, r[sel], mu, 2)
        k = -powers[0]
        amp = np.polyfit(r[sel] ** (-k), p4[sel], 0)[0] if False else None  # noqa: F841
        A = np.vstack([r[sel] ** (N if name == "l" else -N)]).T
        pc = np.linalg.lstsq(A, p4[sel] - Pfit, rcond=None)[0][0]
        out[f"p_extra_{name}"] = pc * R ** (N if name == "l" else -N)
        out[f"fit_rel_{name}"] = rel
    # pressure part not explained by the Stokes flow: a harmonic pressure (r^4 inside, r^-4 outside)
    # is a static field; include it in the normal stresses
    J4 = (out["srr_v"] - out["p_extra_v"]) - (out["srr_l"] - out["p_extra_l"])
    K4 = out["srt_v"] - out["srt_l"]
    out["J4"], out["K4"] = J4, K4
    X, Y = R * J4 - 15 * sigma * m["a4"], R * K4
    out["X"], out["Y"] = X, Y
    out["T4"], out["P4"] = (2 * Y - X) / 7, (Y - 4 * X) / 14
    out["a4_bulk"] = R * J4 / (15 * sigma)
    return out


if __name__ == "__main__":
    import json

    res = []
    for path in sys.argv[1:]:
        lam = float(Path(path).stem.split("_")[1])
        L = int(round((Path(path).stat().st_size / 40) ** 0.5))
        o = conditions(path, L)
        o["L"], o["file"] = L, Path(path).name
        o["Lambda"] = lam
        res.append(o)
        print(
            f"Lambda={lam:.4f} R={o['R']:.2f} a4={o['a4']:+.2e} m_l={o['m_l']:+.2e} m_v={o['m_v']:+.2e} "
            f"ut_l={o['ut_l']:+.2e} ut_v={o['ut_v']:+.2e} RJ4={o['R'] * o['J4']:+.2e} RK4={o['Y']:+.2e} "
            f"T4={o['T4']:+.2e} P4={o['P4']:+.2e} a4_bulk={o['a4_bulk']:+.2e} fit={o['fit_rel_l']:.2f},{o['fit_rel_v']:.2f}"
        )
    json.dump(res, open(f"{WORK}/diag/interface_stress.json", "w"), indent=1)
