"""Check the closed-form steady equations (with flow) on converged sc2d fields.

    r_i = [3 e_i.(F + J) - 2 T_i (rho + E2_i/w_i) - 2 Lambda T_i S_i/w_i] / (1 - 4 Lambda T_i^2)
    momentum:  sum_i w_i e_i r_i = J        mass:  sum_i w_i T_i r_i = 0
with J = rho u/(tau- - 1/2), E2_i = w_i rho (4.5 (e_i.u)^2 - 1.5 u^2) (the only non-Lambda term),
S_i = w_i (9 (e_i.u)(e_i.F) - 3 u.F)/(tau- - 1/2), T_i = tanh(e_i.grad/2).
Evaluated exactly in Fourier space (periodic box), in the form free of the tan singularity.
"""

import sys

import numpy as np

E = np.array(
    [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)


def residuals(rho, ux, uy, fx, fy, tp, lam, drop_e2=False):
    L = rho.shape[0]
    tm = 0.5 + lam / (tp - 0.5)
    q = tm - 0.5
    k = 2 * np.pi * np.fft.fftfreq(L)
    ky, kx = np.meshgrid(k, k, indexing="ij")  # arrays are [y, x]
    jx, jy = rho * ux / q, rho * uy / q
    mom = np.zeros((2, L, L), complex)
    mass = np.zeros((L, L), complex)
    for (ex, ey), w in zip(E, W):
        th = (kx * ex + ky * ey) / 2
        c, s = np.cos(th), np.sin(th)
        eu, ef = ex * ux + ey * uy, ex * fx + ey * fy
        e2 = rho * (4.5 * eu**2 - 1.5 * (ux**2 + uy**2))
        sp = (9 * eu * ef - 3 * (ux * fx + uy * fy)) / q
        a = np.fft.fft2(3 * (ex * (fx + jx) + ey * (fy + jy)))
        bb = np.fft.fft2(rho + (0 if drop_e2 else e2) + lam * sp)
        den = c**2 + 4 * lam * s**2
        r = (c**2 * a - 2j * s * c * bb) / den  # r_i
        tr = 1j * s * (c * a - 2j * s * bb) / den  # T_i r_i
        mom[0] += w * ex * r
        mom[1] += w * ey * r
        mass += w * tr
    mom[0] -= np.fft.fft2(jx)
    mom[1] -= np.fft.fft2(jy)
    out = {
        "momentum": np.abs(np.fft.ifft2(mom, axes=(1, 2))).max(),
        "mass": np.abs(np.fft.ifft2(mass)).max(),
        "scale_F": np.hypot(fx, fy).max(),
        "scale_J": np.hypot(jx, jy).max(),
    }
    return out


if __name__ == "__main__":
    name, L, tp, lam = (
        sys.argv[1],
        int(sys.argv[2]),
        float(sys.argv[3]),
        float(sys.argv[4]),
    )
    a = np.fromfile(name).reshape(5, L, L)
    for drop in (False, True):
        r = residuals(*a, tp, lam, drop_e2=drop)
        print(
            ("without E2: " if drop else "exact:      ")
            + "  ".join(f"{k}={v:.2e}" for k, v in r.items())
        )
