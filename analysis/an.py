import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isotropy as iso
from scipy.ndimage import spline_filter
from scipy.optimize import brentq


def load(name, L):
    a = np.fromfile(name).reshape(5, L, L)
    return a  # rho,ux,uy,Fx,Fy ; index [y,x]


def bulks(rho):
    L = rho.shape[0]
    c = iso.periodic_centroid(np.clip(rho - 0.5 * (rho.max() + rho.min()), 0, None))
    y, x = np.indices(rho.shape)
    dy = (y - c[0] + L / 2) % L - L / 2
    dx = (x - c[1] + L / 2) % L - L / 2
    r = np.hypot(dx, dy)
    return c, r, dx, dy


def measure(rho, level=None, nth=720):
    L = rho.shape[0]
    c, r, dx, dy = bulks(rho)
    rin = rho[r < 3].mean()
    rout = rho[(np.abs(dx) > L / 2 - 2) & (np.abs(dy) > L / 2 - 2)].mean()
    phi = (rho.mean() - rout) / (rin - rout)
    Req = L * math.sqrt(phi / math.pi)
    coef = spline_filter(rho, order=3, mode="grid-wrap")
    th = 2 * math.pi * np.arange(nth) / nth
    d = np.stack((np.cos(th), np.sin(th)), axis=1)

    def area(lv):
        rad = iso.ray_radii(coef, c, d, lv, Req, True)
        return 0.5 * np.mean(rad**2) * 2 * math.pi

    if level is None:
        lo, hi = rout + 0.1 * (rin - rout), rin - 0.1 * (rin - rout)
        level = brentq(lambda lv: area(lv) - phi * L * L, lo, hi, xtol=1e-10)
    out = iso.cylinder_modes(rho, level, True, Req)
    out.update(level=level, phi=phi, Req=Req, rin=rin, rout=rout)
    return out


if __name__ == "__main__":
    L = int(sys.argv[2])
    a = load(sys.argv[1], L)
    o = measure(a[0])
    sp = np.hypot(a[1], a[2]).max()
    print(
        f"Req={o['Req']:.4f} level={o['level']:.4f} a4={o['a4']:+.6f} a4R={o['a4'] * o['Req']:+.5f} b4={o['b4']:+.1e} a8={o['a8']:+.2e} a12={o['modes']['a12']:+.2e} centre={np.round(o['centre'], 3)} umax={sp:.4f} rin={o['rin']:.5f} rout={o['rout']:.6f}"
    )
