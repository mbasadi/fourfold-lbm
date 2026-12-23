"""Flat interfaces with through-flux: the kinetic relation, from the exact steady equations.

Periodic slab (theory/flat1d.py, normal (a, b)) holding two interfaces of the same orientation. A mean
normal flux Jn (reduced units, J = j/q) is imposed, so mass evaporates at the interface whose outward
normal is +n (interface 1) and condenses at the other (interface 2). A steady state needs the two
interfaces at different pressures; two smooth "fans" (zero net external force, A phi_l in the liquid,
-A phi_v in the vapor, along n) supply the pressure difference. A is an unknown; one extra condition
pins the interface position (the density at one node), which selects the lattice offset.

At linear order the liquid density next to an interface carrying flux m is rho_l = rho_l* + m / K
(rho_l*: the static state at that offset), so from the pair:
    rho_l* = (rho_l1 + rho_l2)/2,   1/K = (rho_l1 - rho_l2)/(2 m).
Also reported: the vapor slip (tangential velocity of the vapor relative to the liquid, in the
counter-clockwise tangent of each interface's outward normal).
"""

import numpy as np
from scipy.optimize import root

from flat1d import Flat


class FanSlab(Flat):
    def __init__(self, normal, n, lam, fan_width=3.0, **kw):
        super().__init__(normal, n, lam, **kw)
        k = float(np.sqrt((np.array(normal) ** 2).sum()))
        k = np.sqrt((np.array(normal) ** 2).sum())
        self.nh = np.array(normal) / k
        if len(normal) == 3:  # any unit tangent (only used for the slip diagnostic)
            t = np.cross(self.nh, [0.0, 0.0, 1.0] if abs(self.nh[2]) < 0.9 else [1.0, 0.0, 0.0])
            self.th = t / np.linalg.norm(t)
        else:
            self.th = np.array([-self.nh[1], self.nh[0]])
        idx = np.arange(n)
        w = fan_width * k

        def bump(c):
            d = (idx - c + n / 2) % n - n / 2
            g = np.exp(-0.5 * (d / w) ** 2)
            return g / g.sum()

        self.phi = bump(n / 2) - bump(0)  # liquid centre n/2, vapor centre 0
        self.Jn = 0.0
        self.pin = None

    def force(self, r):
        F = super().force(r)
        return F + self.A * self.phi[None, :] * self.nh[:, None]

    def residual_full(self, x, mass):
        n = self.n
        self.A = x[-1]
        y = x[:-1]
        res = Flat.residual(self, y, mass)
        J = y[n:].reshape(self.d, n)
        # Flat.residual added mean(J) to the momentum rows (zero mean momentum); shift the target
        target = self.Jn * self.nh
        res[n:] -= np.repeat(target, n)
        k, val = self.pin
        return np.concatenate([res, [y[k] - val]])

    def solve_flux(self, r0, J0, A0, mass, Jn):
        self.Jn = Jn
        x0 = np.concatenate([r0, J0.ravel(), [A0]])
        sol = root(self.residual_full, x0, args=(mass,), method="hybr",
                   options={"xtol": 1e-13, "maxfev": 400000})
        x = sol.x
        err = np.abs(self.residual_full(x, mass)).max()
        self.A = x[-1]
        return x[: self.n], x[self.n : -1].reshape(self.d, self.n), x[-1], err

    def interfaces(self, r):
        """Positions (index) of the two interfaces: right (outward +n) and left."""
        n = self.n
        mid = 0.5 * (r.max() + r.min())
        s = np.sign(r - mid)
        cross = np.where(s != np.roll(s, -1))[0]
        right = [c for c in cross if r[c] > mid]  # liquid at c, vapor at c+1
        left = [c for c in cross if r[c] < mid]
        return right[0], left[0]

    def plateau(self, r, J, c, side, depth_phys=(4.0, 8.0)):
        """Mean density and velocity between depth_phys (physical units) away from index c on one side."""
        k = np.sqrt((self.nu**2).sum())
        i0, i1 = int(depth_phys[0] * k), int(depth_phys[1] * k)
        idx = (c + side * np.arange(i0, i1)) % self.n
        rr = r[idx]
        u = J[:, idx] / rr[None, :]
        return rr.mean(), (self.nh @ u).mean(), (self.th @ u).mean()


def kinetic(normal, lam, Jn_list=(2e-3,), n_phys=48, offset_shift=0.0, verbose=False):
    k = float(np.sqrt((np.array(normal) ** 2).sum()))
    n = int(round(n_phys * k))
    fs = FanSlab(normal, n, lam)
    # static state first (A = 0, Jn = 0), from the flat1d solver
    fs.A = 0.0
    r0 = fs.initial(shift=offset_shift)
    r_s, J_s, e_s = Flat.solve(fs, r0)
    c1, c2 = fs.interfaces(r_s)
    fs.pin = (c1, r_s[c1])
    mass = r_s.sum()
    out = []
    r, J, A = r_s, J_s, 0.0
    for Jn in Jn_list:
        r, J, A, err = fs.solve_flux(r, J, A, mass, Jn)
        c1, c2 = fs.interfaces(r)
        l1 = fs.plateau(r, J, c1, -1)
        v1 = fs.plateau(r, J, c1 + 1, +1)
        l2 = fs.plateau(r, J, c2 + 1, +1)
        v2 = fs.plateau(r, J, c2, -1)
        row = dict(normal=normal, Lambda=lam, Jn=Jn, A=A, err=err,
                   rho_l1=l1[0], rho_v1=v1[0], rho_l2=l2[0], rho_v2=v2[0],
                   slip1=v1[2] - l1[2], slip2=-(v2[2] - l2[2]),
                   rho_l_static=fs.plateau(r_s, J_s, fs.interfaces(r_s)[0], -1)[0])
        row["rho_l_star"] = 0.5 * (row["rho_l1"] + row["rho_l2"])
        row["invK"] = (row["rho_l1"] - row["rho_l2"]) / (2 * Jn) if Jn else np.nan
        out.append(row)
        if verbose:
            print({kk: (round(v, 7) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
    return out


if __name__ == "__main__":
    import sys

    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
    for normal in [(1, 0), (2, 1), (1, 1)]:
        kinetic(normal, lam, Jn_list=(1e-3, 2e-3, -2e-3), verbose=True)
