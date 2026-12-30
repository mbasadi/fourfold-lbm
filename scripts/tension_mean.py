"""Tension of flat interfaces against the orientation (lattice virial of the static flat states at Lambda = 1/4), and its mean over all orientations, compared with
the average of the axis-normal and diagonal values that the paper uses (theory/virial_tension.py). -> data/closure/tension_mean.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
from closure_predict import VARIANTS  # noqa: E402
from flat1d import Flat  # noqa: E402

NORMALS = ((1, 0), (5, 1), (3, 1), (2, 1), (3, 2), (1, 1))


def tension(N, kw, lam=0.25, taup=1.0, width=64, positions=8):
    k = float(np.hypot(*N))
    fl = Flat(N, int(round(width * k)), lam, q=lam / (taup - 0.5), **kw)
    r, J, _ = fl.solve()
    m0, dm, out = r.sum(), 2 * (r.max() - r.min()), []
    n, t = np.array(N) / k, np.array([-N[1], N[0]]) / k
    for s in np.linspace(0, 1, positions + 1)[:-1] if N in ((1, 0), (1, 1)) else (0.0,):
        r, J, e = fl.solve(r0=r, J0=J, mass=m0 + s * dm)
        if e > 1e-10:
            continue
        u, F, p = fl.q * J / r, fl.force(r), 1 - np.exp(-r)
        pi = r * np.einsum("an,bn->abn", u, u) + (taup - 0.5) * (np.einsum("an,bn->abn", u, F) + np.einsum("an,bn->abn", F, u))
        for ee, w in fl.stencil:
            pi = pi + 0.5 * fl.g * w * np.outer(ee, ee)[:, :, None] * (p * np.roll(p, -int(ee @ fl.nu)))[None, None, :]
        out.append((np.einsum("a,abn,b->", n, pi, n) - np.einsum("a,abn,b->", t, pi, t)) / k / 2)
    return float(np.mean(out))


if __name__ == "__main__":
    res = {}
    for name in ("G-5.0", "G-5.5", "G-5.8", "stencil6", "stencil8"):
        s = np.array([tension(N, VARIANTS[name]) for N in NORMALS])
        th, g = np.array([np.arctan2(N[1], N[0]) for N in NORMALS]), np.linspace(0, np.pi / 4, 2001)
        mean = float(np.trapezoid(CubicSpline(th, s, bc_type=((1, 0.0), (1, 0.0)))(g), g) * 4 / np.pi)
        res[name] = dict(sigma=s.tolist(), mean=mean, half_sum=float((s[0] + s[-1]) / 2))
        print(f"{name:8s} {np.round(s, 5)}, mean over the orientations {mean:.5f}, axis and diagonal {(s[0] + s[-1]) / 2:.5f}, difference {100 * (mean / (s[0] + s[-1]) * 2 - 1):+.2f}%, anisotropy {100 * (s[0] - s[-1]) / mean:.1f}%")
    json.dump(res, open(ROOT / "data/closure/tension_mean.json", "w"), indent=1)
