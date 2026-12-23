"""Mechanical tension of steady flat interfaces from the lattice virial.

For a steady state, the stress integrated over a periodic domain is
    int Pi = c_s^2 M I + sum_x [rho u u + (tau+ - 1/2)(u F + F u)] + (G/2) sum_x sum_i w_i e_i e_i psi(x) psi(x + e_i),
the kinetic part following from the k = 0 component of the symmetric populations (manuscript Prop. 1)
and the bond part from the pair form of the Shan-Chen force. For a slab with two interfaces:
    axis normal (1,0):  sigma = sum_n (Pi_xx - Pi_yy)/2       (per unit tangential length, one row)
    diagonal (1,1):     sigma = sum_n Pi_xy / sqrt(2)          (lines n = x + y)
"""

import numpy as np
from flat1d import E, Flat, W


def tension(fl, r, J, taup):
    q = fl.q
    u = q * J / r
    F = fl.force(r)
    psi = 1 - np.exp(-r)
    kin = r * np.einsum("an,bn->abn", u, u) + (taup - 0.5) * (
        np.einsum("an,bn->abn", u, F) + np.einsum("an,bn->abn", F, u)
    )
    bond = np.zeros((2, 2, fl.n))
    for i in range(9):
        e = E[i]
        bond += (
            0.5
            * fl.g
            * W[i]
            * np.outer(e, e)[:, :, None]
            * (psi * np.roll(psi, -fl.sig[i]))[None, None, :]
        )
    pi = kin + bond
    if tuple(fl.nu) == (1, 0):
        return (pi[0, 0] - pi[1, 1]).sum() / 2
    return pi[0, 1].sum() / np.sqrt(2)


def states(normal, lam, taup=1.0, n=64, positions=12):
    """Steady states across one lattice period of interface positions (continuation in mass)."""
    q = lam / (taup - 0.5)
    fl = Flat(normal, n, lam, q=q)
    r, J, res = fl.solve()
    m0 = r.sum()
    dm = 2 * (r.max() - r.min())
    out = []
    for t in np.linspace(0, 1, positions + 1)[:-1]:
        r, J, res = fl.solve(r0=r, J0=J, mass=m0 + t * dm)
        if res < 1e-10:
            out.append((r.min(), tension(fl, r, J, taup)))
    return np.array(out)


if __name__ == "__main__":
    import sys

    lams = (
        [float(x) for x in sys.argv[1].split(",")]
        if len(sys.argv) > 1
        else [0.0625, 0.1, 1 / 6, 0.25, 0.5625, 2.25]
    )
    for lam in lams:
        ax = states((1, 0), lam)
        dg = states((1, 1), lam)
        sa, sd = ax[:, 1].mean(), dg[:, 1].mean()
        eps = (sa - sd) / (sa + sd)
        print(
            f"Lambda={lam:.4f}: sigma_axis={sa:.5f} [{ax[:, 1].min():.5f},{ax[:, 1].max():.5f}] n={len(ax)}  sigma_diag={sd:.5f} [{dg[:, 1].min():.5f},{dg[:, 1].max():.5f}] n={len(dg)}  eps={eps:+.2e}",
            flush=True,
        )
