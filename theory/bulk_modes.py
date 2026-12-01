"""Decaying bulk modes of the steady flat-state equations (D2Q9, TRT + Guo, Shan-Chen), linearized about a uniform
phase at rest: perturbations exp(i k phi) along the normal at angle theta; roots of det L(k) = 0 with Im k > 0 give
modes decaying away from an interface with length 1/Im k. Usage: bulk_modes.py LAMBDA DEG [rho]"""
import sys
import numpy as np
from scipy.optimize import fsolve
from flat1d import E as E2, W as W2, G, psi, RHO_L

def dpsi(r, h=1e-6):
    return (psi(r + h) - psi(r - h)) / (2 * h)

def Lmat(k, theta, lam, rho):
    n = np.array([np.cos(theta), np.sin(theta)])
    p0, dp = psi(rho), dpsi(rho)
    # force response: dF = -G psi(rho) sum_w w e psi'(rho) dr e^{ik e.n}
    st = [(e, w) for e, w in zip(E2, W2) if w < 4 / 9]
    Fk = -G * p0 * dp * sum(w * e * np.exp(1j * k * (e @ n)) for e, w in st)  # vector per unit dr
    M = np.zeros((3, 3), complex)
    for i in range(9):
        e, Wi = E2[i], W2[i]
        x = k * (e @ n)
        c, s = np.cos(x / 2), np.sin(x / 2)
        den = c**2 + 4 * lam * s**2
        ma, mb, ta, tb = c**2 / den, -2j * s * c / den, 1j * s * c / den, 2 * s**2 / den
        # local fields per unknown (dr, dJx, dJy): a = 3 (e.F + e.J), b = dr
        a = np.array([3 * (e @ Fk), 3 * e[0], 3 * e[1]])
        b = np.array([1.0, 0, 0])
        M[0] += Wi * (ta * a + tb * b)
        M[1:] += Wi * np.outer(e, ma * a + mb * b)
    M[1, 1] -= 1; M[2, 2] -= 1
    return M

def det(kv, theta, lam, rho):
    d = np.linalg.det(Lmat(kv[0] + 1j * kv[1], theta, lam, rho))
    return [d.real, d.imag]

if __name__ == "__main__":
    lam, deg = float(sys.argv[1]), float(sys.argv[2]); rho = float(sys.argv[3]) if len(sys.argv) > 3 else RHO_L
    th = np.radians(deg)
    roots = []
    for kr in np.linspace(0, 6.5, 66):
        for ki in (0.05, 0.1, 0.2, 0.4, 0.8, 1.5):
            sol, info, ier, msg = fsolve(det, [kr, ki], args=(th, lam, rho), full_output=True)
            if ier == 1 and sol[1] > 1e-6 and np.hypot(*det(sol, th, lam, rho)) < 1e-10:
                k = sol[0] + 1j * sol[1]
                if all(abs(k - r) > 1e-5 for r in roots):
                    roots.append(k)
    roots.sort(key=lambda k: k.imag)
    print(f"Lambda {lam} theta {deg} rho {rho:.4f}: slowest decaying modes (k, decay length 1/Im k):")
    for k in roots[:8]:
        print(f"   k = {k.real:+.4f} {k.imag:+.4f}i   length {1 / k.imag:.2f}")
