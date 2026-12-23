"""Shape of a 3D drop: equimolar radius and cubic-harmonic amplitude c4 (isotropy.ball_modes;
positive c4 = bulges along the lattice axes). The contour level is chosen so that the ray-traced
volume equals the equimolar volume."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isotropy as iso
from scipy.ndimage import spline_filter
from scipy.optimize import brentq


def load(name, L, Lz=None):
    Lz = Lz or L
    return np.fromfile(name).reshape(
        7, Lz, L, L
    )  # rho, ux, uy, uz, Fx, Fy, Fz; index [z, y, x]


def measure(rho):
    L = rho.shape[0]
    mid = 0.5 * (rho.max() + rho.min())
    c = iso.periodic_centroid(np.clip(rho - mid, 0, None))
    idx = np.indices(rho.shape)
    d = [(idx[a] - c[a] + L / 2) % L - L / 2 for a in range(3)]
    r = np.sqrt(sum(x**2 for x in d))
    rin = rho[r < 3].mean()
    corner = np.all([np.abs(x) > L / 2 - 2 for x in d], axis=0)
    rout = rho[corner].mean()
    phi = (rho.mean() - rout) / (rin - rout)
    Req = (3 * phi * L**3 / (4 * math.pi)) ** (1 / 3)
    coef = spline_filter(rho, order=3, mode="grid-wrap")
    dirs = iso.fibonacci_sphere(1000)

    def volume(lv):
        rad = iso.ray_radii(coef, c, dirs, lv, Req, True)
        return 4 * math.pi / 3 * np.mean(rad**3)

    lo, hi = rout + 0.1 * (rin - rout), rin - 0.1 * (rin - rout)
    level = brentq(lambda lv: volume(lv) - phi * L**3, lo, hi, xtol=1e-10)
    out = iso.ball_modes(rho, level, True, Req)
    out.update(level=level, phi=phi, Req=Req, rin=float(rin), rout=float(rout))
    return out


if __name__ == "__main__":
    a = load(sys.argv[1], int(sys.argv[2]))
    o = measure(a[0])
    print(
        f"Req={o['Req']:.4f} c4={o['c4']:+.6f} c4R={o['c4'] * o['Req']:+.5f} rms_res={o['rms_residual']:.1e} umax={np.sqrt((a[1:4] ** 2).sum(0)).max():.4f} rin={o['rin']:.5f} rout={o['rout']:.6f}"
    )
