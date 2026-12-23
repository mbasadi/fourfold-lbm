"""Virial tension anisotropy of steady flat interfaces for general force stencils (extends tension.py,
which is D2Q9 only), to compare with the displacement A of drops. eps = (sigma_axis - sigma_diag)/(sum).
Stencils: "0", "6", "8", or "mixA" = (1 - A) D2Q9 + A stencil6 (solver env FORCE_MIX).
Usage: tension_stencil.py LAMBDA"""
import sys

import numpy as np
from flat1d import Flat, force_stencil
from closure_predict import VARIANTS


def mixed(a):
    s0, s6 = dict((tuple(e), w) for e, w in force_stencil("0")), dict((tuple(e), w) for e, w in force_stencil("6"))
    keys = set(s0) | set(s6)
    return [(np.array(k), (1 - a) * s0.get(k, 0) + a * s6.get(k, 0)) for k in sorted(keys)]


def tension(fl, r, J, taup):
    u = fl.q * J / r
    F = fl.force(r)
    psi = 1 - np.exp(-r)
    pi = r * np.einsum("an,bn->abn", u, u) + (taup - 0.5) * (np.einsum("an,bn->abn", u, F) + np.einsum("an,bn->abn", F, u))
    for e, w in fl.stencil:
        pi = pi + 0.5 * fl.g * w * np.outer(e, e)[:, :, None] * (psi * np.roll(psi, -int(e @ fl.nu)))[None, None, :]
    if tuple(fl.nu) == (1, 0):
        return (pi[0, 0] - pi[1, 1]).sum() / 2
    return pi[0, 1].sum() / np.sqrt(2)


def sigma(normal, lam, kw, stencil, taup=1.0, n=64, positions=8):
    q = lam / (taup - 0.5)
    fl = Flat(normal, n, lam, q=q, **{k: v for k, v in kw.items() if k != "stencil"}, stencil="0")
    fl.stencil = stencil
    r, J, res = fl.solve()
    m0, dm = r.sum(), 2 * (r.max() - r.min())
    out = []
    for t in np.linspace(0, 1, positions + 1)[:-1]:
        r, J, res = fl.solve(r0=r, J0=J, mass=m0 + t * dm)
        if res < 1e-10:
            out.append(tension(fl, r, J, taup))
    return float(np.mean(out))


if __name__ == "__main__":
    lam = float(sys.argv[1])
    cases = [("G-5.0", VARIANTS["G-5.0"], force_stencil("0")), ("G-5.5", VARIANTS["G-5.5"], force_stencil("0")),
             ("G-5.8", VARIANTS["G-5.8"], force_stencil("0")), ("stencil6", VARIANTS["G-5.5"], force_stencil("6")),
             ("stencil8", VARIANTS["G-5.5"], force_stencil("8"))] + \
            [(f"mix{a}", VARIANTS["G-5.5"], mixed(a)) for a in (-0.5, 0.5)]
    for name, kw, st in cases:
        sa, sd = sigma((1, 0), lam, kw, st), sigma((1, 1), lam, kw, st)
        print(f"{name:9s} Lambda {lam}: sigma_axis {sa:.5f} sigma_diag {sd:.5f} eps {(sa - sd) / (sa + sd):+.4f}  delta_sigma {sa - sd:+.5f}", flush=True)
