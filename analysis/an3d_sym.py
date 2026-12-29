"""Shape of a node-centred 3D drop from the output of solver/sc3d_sym (octant 0..L/2). Same definitions as analysis/an3d.py: contour level that encloses the
equimolar volume, cubic harmonic amplitude c4 from a least-squares fit on the rays of a Fibonacci sphere; positive c4: bulges along the lattice axes.
an3d_sym.py FILE [FILE ...]"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isotropy as iso
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import brentq


def load(name):
    """rho, ux, uy, uz on the octant, index [z, y, x]"""
    a = np.fromfile(name)
    M = round((a.size / 4) ** (1 / 3))
    return a.reshape(4, M, M, M)


def radii(coef, dirs, level, guess):
    """distance from the centre to the level (outermost crossing), cubic spline with mirror planes at the nodes 0 and L/2"""
    f = lambda s: map_coordinates(coef, (s[..., None] * dirs).reshape(-1, 3).T, order=3, mode="mirror", prefilter=False).reshape(s.shape)  # noqa: E731
    s = np.linspace(0.8 * guess, 1.2 * guess, 161)[:, None] * np.ones(len(dirs))
    v = f(s) > level
    k = len(s) - 1 - np.argmax((v[:-1] & ~v[1:])[::-1], axis=0) - 1
    i = np.arange(len(dirs))
    lo, hi = s[k, i], s[k + 1, i]
    for _ in range(36):
        m = 0.5 * (lo + hi)
        up = f(m) > level
        lo, hi = np.where(up, m, lo), np.where(up, hi, m)
    return 0.5 * (lo + hi)


def measure(rho, count=1000):
    M = rho.shape[0]
    L = 2 * (M - 1)
    w = np.ones(M) * 2
    w[[0, -1]] = 1  # nodes on the mirror planes count once
    mean = float(np.einsum("zyx,z,y,x", rho, w, w, w) / L**3)
    g = np.arange(M) ** 2
    r2 = g[:, None, None] + g[None, :, None] + g[None, None, :]
    q = (w[:, None, None] * w[None, :, None] * w[None, None, :])[:4, :4, :4]
    near = r2[:4, :4, :4] < 9
    rin = float((rho[:4, :4, :4] * q)[near].sum() / q[near].sum())
    rout = float(rho[-2:, -2:, -2:].mean())
    vol = (mean - rout) / (rin - rout) * L**3
    Req = (3 * vol / (4 * math.pi)) ** (1 / 3)
    coef = spline_filter(rho, order=3, mode="mirror")
    d = np.abs(iso.fibonacci_sphere(count))  # the octant contains the image of every direction
    lv = brentq(lambda z: 4 * math.pi / 3 * np.mean(radii(coef, d, z, Req) ** 3) - vol, rout + 0.1 * (rin - rout), rin - 0.1 * (rin - rout), xtol=1e-10)
    r = radii(coef, d, lv, Req)
    y = r / r.mean() - 1
    A = np.column_stack((np.ones(count), iso.k4(d)))
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return dict(Req=Req, c4=float(c[1]), rms_res=float(np.sqrt(np.mean((y - A @ c) ** 2))), rho_l=rin, rho_v=rout, level=float(lv))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        a = load(f)
        o = measure(a[0])
        print(f, f"Req {o['Req']:.6f} c4R {o['c4'] * o['Req']:+.9f} rho_l {o['rho_l']:.8f} rho_v {o['rho_v']:.8f} umax {np.sqrt((a[1:] ** 2).sum(0)).max():.6f} rms_res {o['rms_res']:.2e}")
