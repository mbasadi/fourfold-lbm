"""Matched second-order intercepts without polynomial extrapolation of the fields.

In the bulk the second-order fields solve L(-i d/dphi) P2 = -S2 with the uniform-phase operator of bulk_modes.Lmat
(D2Q9 TRT + Guo + Shan-Chen, linearized at rest; unknowns (rho, Jx, Jy), rows mass, mom_x, mom_y). L(0) = 0, so the
homogeneous polynomial solutions are constants (and a linear tangential momentum). For a polynomial fit of the bulk
source S2 on [a, b] lu, the particular polynomial solution P_p with zero constants is unique; the matched intercepts
(outer limits continued to phi = 0) are then the constants  Gamma2 = mean(r2 - r_p),  Jc = mean(Jn2 - Jn_p)  over [a, b]:
no extrapolation of the computed fields, only of the smooth source, as the outer source is continued to the interface.
Usage (module): matched(npz, theta, side, a, b, ds) -> dict"""
import math
import numpy as np
from bulk_modes import Lmat
from flat1d import RHO_L

def taylor_L(theta, lam, rho, M=7, kmax=0.25, n=41):
    ks = np.linspace(-kmax, kmax, n)
    Ls = np.array([Lmat(k, theta, lam, rho) for k in ks])          # n x 3 x 3
    V = np.vander(ks, M + 1, increasing=True)                     # n x (M+1)
    coef = np.linalg.lstsq(V, Ls.reshape(n, 9), rcond=None)[0]    # (M+1) x 9
    return coef.reshape(M + 1, 3, 3)                              # L(k) = sum_m Lm k^m

def particular(Lm, Spoly, D):
    """Spoly: 3 x (ds+1) coefficients (increasing powers) of S rows; returns 3 x (D+1) coefficients of P with zero
    constants solving sum_m Lm (-i)^m d^m P = -S (least squares over powers 0..D)."""
    M = Lm.shape[0] - 1
    # unknowns: for each field c, coefficients j = 1..D
    idx = [(c, j) for c in range(3) for j in range(1, D + 1)]
    A = np.zeros((3 * (D + 1), len(idx)), complex); rhs = np.zeros(3 * (D + 1), complex)
    for col, (c, j) in enumerate(idx):
        for m in range(0, min(M, j) + 1):
            p = j - m; fac = math.factorial(j) / math.factorial(p) * (-1j) ** m
            for r in range(3):
                A[r * (D + 1) + p, col] += Lm[m, r, c] * fac
    for r in range(3):
        for p in range(min(Spoly.shape[1], D + 1)):
            rhs[r * (D + 1) + p] = -Spoly[r, p]
    Ar = np.vstack([A.real, A.imag]); br = np.r_[rhs.real, rhs.imag]
    x, res, rk, sv = np.linalg.lstsq(Ar, br, rcond=None)
    P = np.zeros((3, D + 1))
    for col, (c, j) in enumerate(idx):
        P[c, j] = x[col]
    resid = np.abs(Ar @ x - br).max()
    return P, resid

def matched(z, theta, side, a, b, ds=3, D=6, lam=0.25, rho=None, L=192.0):
    zz = ((z["z"] + L / 2) % L) - L / 2; n = len(zz)
    rho = RHO_L if (rho is None and side < 0) else rho
    if rho is None:
        rho = float(np.median(z["r0"][(zz > 20) & (zz < 40)]))
    sel = (side * zz > a) & (side * zz < b)
    S = z["S2"]; rows = [S[:n], S[n:2 * n], S[2 * n:]]
    Spoly = np.array([np.polynomial.polynomial.polyfit(zz[sel], s[sel], ds) for s in rows])
    Lm = taylor_L(theta, lam, rho)
    P, resid = particular(Lm, Spoly, D)
    x = zz[sel]
    rp = np.polynomial.polynomial.polyval(x, P[0])
    Jp = np.array([np.polynomial.polynomial.polyval(x, P[1]), np.polynomial.polynomial.polyval(x, P[2])])
    nh = z["nh"]; Jn = nh @ z["J2"][:, sel]; Jnp = nh @ Jp
    dr = z["r2"][sel] - rp; dj = Jn - Jnp
    return dict(Gamma=float(dr.mean()), Gamma_spread=float(np.ptp(dr)), Jc=float(dj.mean()), Jc_spread=float(np.ptp(dj)),
                resid=float(resid), rho=rho)
