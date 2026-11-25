"""3D (D3Q19) closure of the size-independent cubic anisotropy of spheres from flat interfaces.

Per orientation n (fundamental domain a >= b >= c >= 0): static plateau rho*(n) (offsets averaged) and
kinetic coefficient K(n) (theory/fan1d.py, least squares). Reduced flux J(n) = K (rho_l0 - rho*);
J is fitted with cubic invariants {1, s4, s6, p} (s4 = sum n^4, s6 = sum n^6, p = nx^2 ny^2 nz^2);
rho_l0 from <J> = 0 over the sphere; projection on the unit-RMS harmonic k4 (as analysis/isotropy.py).
Outer Stokes flow of degree 4 plus layer jump conditions (theory/stokes_mode3d.py), rho_v << rho_l:
   c4 = -[(1026 rho_l + 1053 rho_v)/(1080 (rho_l + rho_v))] nu m_k4 / sigma  - (1/6) nu rho_v s_k4/sigma (slip, neglected)
with nu m = Lambda J / 3. Usage: closure3d.py out.json Lambda [Lambda ...]"""
import json
import sys

import numpy as np
from scipy.optimize import brentq

import closure_predict as cp

ORIENT = [(4, 1, 0), (3, 1, 0), (2, 1, 0), (3, 2, 0), (1, 1, 0), (4, 1, 1), (3, 1, 1), (2, 1, 1), (3, 2, 1),
          (2, 2, 1), (3, 3, 1), (3, 2, 2), (3, 3, 2), (1, 1, 1)]
SIGMA, RL, RV = 0.059, 2.2469301651685667, 0.055759661281720184


def fib(n=20000):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def basis(n):
    n = np.abs(n)
    return np.column_stack([np.ones(len(n)), (n**4).sum(1), (n**6).sum(1), (n[:, 0] * n[:, 1] * n[:, 2]) ** 2])


def k4(n):
    raw = (n**4).sum(1) - 0.6
    return raw / np.sqrt(np.mean(raw**2))


def axis_offset(lam, shifts=8):
    rs, Ks = [], []
    for i in range(shifts):
        K, err, r = cp.kinetic_K_lsq((1, 0), lam, mass_shift=i / shifts)
        if err < 1e-10:
            rs.append(r)
            Ks.append(K)
    return float(np.mean(rs)), float(np.mean(Ks))


def predict(lam):
    cp.KW = cp.VARIANTS["G-5.5"]
    nv, rs, Ks = [(1, 0, 0)], [], []
    r_ax, K_ax = axis_offset(lam)
    rs.append(r_ax)
    Ks.append(K_ax)
    for o in ORIENT:
        r_mean, _, _ = cp.static_rho(o, lam, n_phys=48)
        K, err, _ = cp.kinetic_K_lsq(o, lam, n_phys=64)
        nv.append(o)
        rs.append(r_mean)
        Ks.append(K if err < 1e-10 else np.nan)
        print(f"   {o}: rho* {r_mean:.6f}  K {K:+.4f}  err {err:.0e}", flush=True)
    N = np.array(nv, float)
    N /= np.linalg.norm(N, axis=1)[:, None]
    rs, Ks = np.array(rs), np.array(Ks)
    Ks[~np.isfinite(Ks)] = np.nanmean(Ks)
    X = basis(N)
    S = fib()
    XS, k4S = basis(S), k4(S)

    def coeffs(rho0):
        J = Ks * (rho0 - rs)
        c, *_ = np.linalg.lstsq(X, J, rcond=None)
        JS = XS @ c
        return JS.mean(), (JS * k4S).mean(), np.abs(X @ c - J).max()

    rho0 = brentq(lambda x: coeffs(x)[0], rs.min() - 0.05, rs.max() + 0.05, xtol=1e-13)
    _, Jk4, resid = coeffs(rho0)
    coef = (1026 * RL + 1053 * RV) / (1080 * (RL + RV))
    c4 = -coef * (lam / 3) * Jk4 / SIGMA
    return dict(Lambda=lam, normals=[list(x) for x in nv], rho_star=rs.tolist(), K=Ks.tolist(), rho_l0=rho0,
                J_k4=Jk4, fit_resid=resid, c4_flux=c4)


if __name__ == "__main__":
    out, res = sys.argv[1], []
    for lam in map(float, sys.argv[2:]):
        print(f"Lambda {lam}", flush=True)
        p = predict(lam)
        res.append(p)
        print(f"  rho_l0 {p['rho_l0']:.6f}  J_k4 {p['J_k4']:+.3e}  fit resid {p['fit_resid']:.1e}  c4_flux {p['c4_flux']:+.3e}", flush=True)
        json.dump(res, open(out, "w"), indent=1)
