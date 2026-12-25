"""Spheres: the complete leading-order closure, with the slip and the tension anisotropy of 3D flat states.

c4 = -[(1026 rho_l + 1053 rho_v) nu m + (20 rho_l + 40 rho_v) T4 + 180 nu rho_l rho_v s - (100 rho_l + 80 rho_v) tau]
     / (1080 (rho_l + rho_v) sigma)
(theory/stokes_mode3d.py, theory/sphere_layer.py), with
  tau : in-plane part of the surface stress. For a general cubic orientation gamma = T P + D with D traceless in the
        tangent plane; div_s D adds tau grad_s Y to the shear balance, tau = -<D : grad_s grad_s Y>/20 (added
        2026-12-23; the earlier version kept only the mean tension),
  m   : cubic-harmonic coefficient of the fourfold flux (theory/closure3d.py, nu m = Lambda J_k4 / 3),
  s   : slip t_v - t_l = s grad_s Y of shear-free flowing flat states carrying the closure flux and the sphere's
        order-one liquid velocity t_l grad_s Y (iterated: t_l = (20 (T4 + tau) + 27 nu m - 180 nu rho_v s)/(180 nu (rho_l+rho_v))),
  T4  : cubic-harmonic coefficient of the tension of those flowing states (link-spread lattice stress),
  sigma: isotropic mean of the static tension.
Y = k4 = (sum n^4 - 3/5)/rms (unit RMS, positive along the axes), as for c4 in analysis/an3d.py.
Flat states: theory/cflat3d.py (continuous normal coordinate, D3Q19), generic orientations of the fundamental
domain (away from the banded (100), (110), (111) directions). Usage: closure3d_full.py LAMBDA [...]"""
import json
import sys
from pathlib import Path

import numpy as np

import cflat3d
from closure3d import basis, fib

ROOT = Path(__file__).resolve().parents[1]
RL, RV = 2.2469301651685667, 0.055759661281720184


def k4raw(n):
    return (n**4).sum(-1) - 0.6


S = fib()
RMS = np.sqrt(np.mean(k4raw(S) ** 2))


def Y(n):
    return k4raw(n) / RMS


def gradY(n):
    g = 4 * n**3 / RMS
    return g - (g * n).sum(-1, keepdims=True) * n


def hessY(n):
    """Second derivatives of Y (Cartesian); only its contraction with a traceless tangential tensor is used."""
    return np.diag(12 * n**2) / RMS


def grad_inv(n):
    """surface gradients of the invariants s4 = sum n^4, s6 = sum n^6, p = (x y z)^2: shape (len(n), 3, 3)."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    gs = [4 * n**3, 6 * n**5, np.column_stack([2 * x * (y * z) ** 2, 2 * y * (x * z) ** 2, 2 * z * (x * y) ** 2])]
    out = []
    for g in gs:
        out.append(g - (g * n).sum(-1, keepdims=True) * n)
    return np.stack(out, axis=1)


def basis6(n):
    """Cubic invariants up to degree 12: 1, e2, e3, e2^2, e2 e3, e3^2 (e2, e3: elementary symmetric functions of n_a^2)."""
    a = np.atleast_2d(n) ** 2
    e2, e3 = a[:, 0] * a[:, 1] + a[:, 1] * a[:, 2] + a[:, 0] * a[:, 2], a.prod(1)
    return np.column_stack([1 + 0 * e2, e2, e3, e2**2, e2 * e3, e3**2])


def orientations(nmax=12, excl=4.0):
    P = np.abs(fib(4000))
    P = -np.sort(-P, axis=1)
    sym = [np.array(v) / np.linalg.norm(v) for v in ((1, 0, 0), (1, 1, 0), (1, 1, 1))]
    keep = []
    for p in P:
        if min(np.degrees(np.arccos(np.clip(p @ s, -1, 1))) for s in sym) < excl:
            continue
        if all(np.degrees(np.arccos(np.clip(p @ k, -1, 1))) > 9.0 for k in keep):
            keep.append(p)
    keep = np.array(keep)
    if len(keep) > nmax:
        idx = np.linspace(0, len(keep) - 1, nmax).round().astype(int)
        keep = keep[idx]
    return keep


def flux_model(lam):
    d = [x for x in json.load(open(ROOT / "data/closure/closure3d.json")) if abs(x["Lambda"] - lam) < 1e-9][0]
    N = np.array(d["normals"], float); N /= np.linalg.norm(N, axis=1)[:, None]
    J = np.array(d["K"]) * (d["rho_l0"] - np.array(d["rho_star"]))
    c, *_ = np.linalg.lstsq(basis(N), J, rcond=None)
    return (lambda n: float((basis(np.atleast_2d(n)) @ c)[0])), d["J_k4"], d["c4_flux"]


def run(lam, tl=0.0, nmax=12, verbose=True):
    q = 2 * lam  # tau_+ = 1
    Jf, Jk4, c4flux = flux_model(lam)
    rows = []
    for n in orientations(nmax):
        fs = cflat3d.CSlab3(n, L=96.0, lam=lam, q=q)
        r, J, e, mass = fs.solve_static()
        sig_s = cflat3d.tension3(fs, r, J)[0]
        c1 = fs.right_interface(r); fs.pin = (c1, r[c1]); fs.set_interface(c1 * fs.h)
        U = tl * gradY(n[None, :])[0]
        Ut = [U @ fs.t1, U @ fs.t2]
        rr, JJ, amp, err = fs.solve_flow(r, J, mass, Jf(n), Ut)
        u = q * JJ / rr
        dz = ((fs.z - fs.z1) + fs.L / 2) % fs.L - fs.L / 2
        sl, sv = (dz > -16) & (dz < -10), (dz > 10) & (dz < 16)
        ul, uv = u[:, sl].mean(1), u[:, sv].mean(1)
        slip = (uv - ul) - ((uv - ul) @ fs.nh) * fs.nh
        sig_f = cflat3d.tension3(fs, rr, JJ)[0]
        T_, Dten = cflat3d.surface_stress(fs, rr, JJ)
        assert abs(T_ - sig_f) < 1e-6, (T_, sig_f)
        rows.append(dict(DH=float((Dten * hessY(n)).sum()), n=n.tolist(), Jn=Jf(n), sigma_static=sig_s, sigma=sig_f, slip=slip.tolist(), ul=ul.tolist(), err=float(max(e, err))))
        if verbose:
            print(f"  n {np.round(n, 3)}: J {Jf(n):+.2e} sigma static {sig_s:.5f} flowing {sig_f:.5f} slip {np.round(slip, 5)} "
                  f"(along gradY {slip @ gradY(n[None, :])[0] / max(np.linalg.norm(gradY(n[None, :])[0]), 1e-12):+.5f}) err {err:.0e}", flush=True)
    N = np.array([x["n"] for x in rows])
    X = basis6(N)
    cs, *_ = np.linalg.lstsq(X, [x["sigma_static"] for x in rows], rcond=None)
    cf, *_ = np.linalg.lstsq(X, [x["sigma"] for x in rows], rcond=None)
    sigS, sigF = basis6(S) @ cs, basis6(S) @ cf
    sigma0, T4s, T4 = sigS.mean(), (sigS * Y(S)).mean(), (sigF * Y(S)).mean()
    dh = np.array([x["DH"] for x in rows])
    cd, *_ = np.linalg.lstsq(X, dh, rcond=None)
    tau, dh_res = -(basis6(S) @ cd).mean() / 20, float(np.abs(X @ cd - dh).max())
    Gi = grad_inv(N)  # (k, 3 invariants, 3)
    A = Gi.transpose(0, 2, 1).reshape(-1, 3)
    b = np.array([x["slip"] for x in rows]).ravel()
    ca, *_ = np.linalg.lstsq(A, b, rcond=None)
    slipS = np.einsum("j,kjd->kd", ca, grad_inv(S))
    gY = gradY(S)
    s = (slipS * gY).sum(1).mean() / (gY * gY).sum(1).mean()
    fit_res = float(np.abs(A @ ca - b).max())
    nu = lam / 3  # tau_+ = 1 -> nu = (tau_+ - 1/2)/3 = 1/6; nu m = Lambda J/3 with J reduced (j = q J)
    num = lam * Jk4 / 3
    den = 1080 * (RL + RV) * sigma0
    c4 = -((1026 * RL + 1053 * RV) * num + (20 * RL + 40 * RV) * T4 + 180 * (1 / 6) * RL * RV * s - (100 * RL + 80 * RV) * tau) / den
    c4_flux_only = -((1026 * RL + 1053 * RV) * num) / den
    tl_new = (20 * (T4 + tau) + 27 * num - 180 * (1 / 6) * RV * s) / (180 * (1 / 6) * (RL + RV))
    return dict(Lambda=lam, tl_used=tl, tl_next=tl_new, sigma0=sigma0, tau=tau, DH_fit_resid=dh_res, T4=T4, T4_static=T4s, s=s, slip_fit_resid=fit_res,
                num=num, c4=c4, c4_flux_only=c4_flux_only, c4_flux_closure3d=c4flux,
                terms=dict(flux=c4_flux_only, T4=-(20 * RL + 40 * RV) * T4 / den, slip=-180 * (1 / 6) * RL * RV * s / den, inplane=(100 * RL + 80 * RV) * tau / den), rows=rows)


if __name__ == "__main__":
    out = []
    for lam in map(float, sys.argv[1:]):
        print(f"Lambda {lam}: pass 1 (no liquid velocity)", flush=True)
        o1 = run(lam, 0.0)
        print(f"  s {o1['s']:+.5f} T4 {o1['T4']:+.2e} (static {o1['T4_static']:+.2e}) sigma0 {o1['sigma0']:.5f} -> t_l {o1['tl_next']:+.5f}", flush=True)
        print(f"Lambda {lam}: pass 2 (t_l {o1['tl_next']:+.5f})", flush=True)
        o2 = run(lam, o1["tl_next"])
        print(f"  s {o2['s']:+.5f} T4 {o2['T4']:+.2e} sigma0 {o2['sigma0']:.5f}; c4 = {o2['c4'] * 1e4:+.2f}e-4 "
              f"(flux {o2['terms']['flux'] * 1e4:+.2f}, T4 {o2['terms']['T4'] * 1e4:+.2f}, slip {o2['terms']['slip'] * 1e4:+.2f}, in-plane {o2['terms']['inplane'] * 1e4:+.2f}; tau {o2['tau']:+.2e}, resid {o2['DH_fit_resid']:.1e}); t_l next {o2['tl_next']:+.5f}", flush=True)
        out.append(dict(pass1=o1, pass2=o2))
        tag = "_".join(sys.argv[1:])
        json.dump(out, open(ROOT / f"data/closure/closure3d_full_{tag}.json", "w"), indent=1)
