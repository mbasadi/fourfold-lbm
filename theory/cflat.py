"""Flat steady interfaces at an arbitrary (real) orientation: continuous-shift form of theory/flat1d.py.

For an irrational normal n = (cos t, sin t) the lattice values phi = n.x are dense, and a continuous
steady profile F(phi) satisfies the exact steady equations (manuscript Prop. 1) with the link shifts
phi -> phi + n.e_i, now real numbers. We represent F on a uniform periodic grid (spacing h, length L) and
apply the shifts spectrally (exact for band-limited profiles). For a rational normal (a, b) with large
|(a, b)| this reproduces theory/flat1d.py; near the axis and the diagonal the continuous profile is one
member of the offset family (no terrace pinning).

Classes: CFlat (static slab), CFanSlab (two interfaces, imposed through-flux Jn, fans of amplitude A).
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve_triangular
from scipy.optimize import least_squares, root

from flat1d import E, G, RHO_L, RHO_V, W, Flat, force_stencil, psi


class _Sol:
    def __init__(self, x):
        self.x = x


def fast_root(fun, x0, args=(), singular=False, tol=2e-14, eps=1e-7, maxit=25, cache=None, lsq=False, **_):
    """Newton with a finite-difference Jacobian, reused while the residual keeps falling by 30x per step. The static
    slab is translation invariant, so its Jacobian is singular: there the matrix is bordered
    with the translation mode; singular = number of fields. cache: dict that
    keeps the factorization between calls with nearby states (imposed fluxes only)."""
    x = np.array(x0, float)
    f = fun(x, *args)
    solve = cache.get(len(x)) if cache is not None else None
    for _it in range(maxit):
        res = np.abs(f).max()
        if res < tol:
            break
        if solve is None:
            Jm = np.empty((len(f), len(x)))
            for k in range(len(x)):
                y = x.copy()
                y[k] += eps
                Jm[:, k] = (fun(y, *args) - f) / eps
            if singular:
                u = np.concatenate([np.roll(c, -1) - np.roll(c, 1) for c in x.reshape(singular, -1)])
                u /= np.linalg.norm(u)  # translation mode: border the matrix with it
                lu = lu_factor(np.block([[Jm, u[:, None]], [u[None, :], np.zeros((1, 1))]]))
                solve = lambda b, lu=lu: lu_solve(lu, np.append(b, 0.0))[:-1]  # noqa: E731
            elif lsq:  # consistent system with a few redundant rows
                Q, Rm = np.linalg.qr(Jm)
                solve = lambda b, Q=Q, Rm=Rm: solve_triangular(Rm, Q.T @ b)  # noqa: E731
            else:
                lu = lu_factor(Jm)
                solve = lambda b, lu=lu: lu_solve(lu, b)  # noqa: E731
            if cache is not None:
                cache[len(x)] = solve
        dx = solve(f)
        xn = x - dx
        fn = fun(xn, *args)
        new = np.abs(fn).max()
        while res > 1e-6 and not new < res and np.abs(dx).max() > 1e-8:  # far from the root: shorten the step
            dx = dx / 2
            xn = x - dx
            fn = fun(xn, *args)
            new = np.abs(fn).max()
        if new > res and res < 1e-11:
            break
        if new > res / 30:
            solve = None
        x, f = xn, fn
    return _Sol(x)


class CFlat(Flat):
    def __init__(self, theta, L=64.0, h=0.25, lam=0.25, q=None, g=G, rho_l=RHO_L, rho_v=RHO_V, stencil="0"):
        self.g, self.rho_l, self.rho_v = g, rho_l, rho_v
        self.theta = theta
        self.nh = np.array([np.cos(theta), np.sin(theta)])
        self.th = np.array([-np.sin(theta), np.cos(theta)])
        self.nu = self.nh  # used by some helpers as the normal
        self.E, self.W = E, W
        self.stencil = force_stencil(stencil)
        self.d = 2
        self.L, self.h = L, h
        self.n = int(round(L / h))
        self.lam, self.q = lam, q
        self.kk = 2 * np.pi * np.fft.fftfreq(self.n, d=h)
        self.cs = self.E @ self.nh  # physical shift of each link along the normal
        ph = np.outer(self.cs, self.kk) / 2
        self.c, self.s = np.cos(ph), np.sin(ph)
        self.den = self.c**2 + 4 * lam * self.s**2
        self.st_shift = [np.exp(1j * self.kk * (e @ self.nh)) for e, _ in self.stencil]
        self.z = np.arange(self.n) * h

    def shift(self, f, mult):
        return np.fft.ifft(np.fft.fft(f) * mult).real

    def force(self, r):
        p = psi(r)
        P = np.fft.fft(p)
        acc = np.zeros((2, self.n))
        for (e, w), m in zip(self.stencil, self.st_shift):
            acc += w * e[:, None] * np.fft.ifft(P * m).real[None, :]
        return -self.g * p * acc

    def residual(self, x, mass):
        # Flat.residual with sums over the grid; mass is h * sum(rho) -> use sums consistently
        return Flat.residual(self, x, mass)

    def initial(self, shift=0.0, frac=0.5, width=2.853):
        x = self.z - self.L / 2 + shift
        d = np.abs(x) - frac * self.L / 2
        return 0.5 * (self.rho_l + self.rho_v) - 0.5 * (self.rho_l - self.rho_v) * np.tanh(2 * d / width)


class CFanSlab(CFlat):
    """Two interfaces (right one: liquid on the low side, outward normal +n), imposed through-flux Jn
    along +n (evaporation at the right interface), fans A (phi_l - phi_v) n in the bulk centres."""

    def __init__(self, theta, fan_width=3.0, **kw):
        super().__init__(theta, **kw)

        def bump(c):
            d = (self.z - c + self.L / 2) % self.L - self.L / 2
            gg = np.exp(-0.5 * (d / fan_width) ** 2)
            return gg / gg.sum()

        self.phi = bump(self.L / 2) - bump(0.0)
        self.A = 0.0
        self.Jn = 0.0
        self.pin = None

    def force(self, r):
        return super().force(r) + self.A * self.phi[None, :] * self.nh[:, None]

    def residual_full(self, x, mass):
        n = self.n
        self.A = x[-1]
        y = x[:-1]
        res = Flat.residual(self, y, mass)
        target = self.Jn * self.nh + getattr(self, "Jt", 0.0) * self.th
        res[n:] -= np.repeat(target, n)
        k, val = self.pin
        return np.concatenate([res, [y[k] - val]])

    def solve_static(self, r0=None, mass=None):
        r0 = self.initial() if r0 is None else r0
        mass = r0.sum() if mass is None else mass
        self.A = 0.0
        sol = fast_root(self.residual, np.concatenate([r0, np.zeros(2 * self.n)]), args=(mass,), singular=3)
        x = sol.x
        return x[: self.n], x[self.n:].reshape(2, self.n), np.abs(self.residual(x, mass)).max()

    def solve_flux(self, r0, J0, A0, mass, Jn, lsq=False):
        self.Jn = Jn
        x0 = np.concatenate([r0, J0.ravel(), [A0]])
        if lsq:
            sol = least_squares(lambda x: self.residual_full(x, mass), x0, xtol=1e-15, ftol=1e-15, gtol=1e-15,
                                max_nfev=400)
        else:
            sol = fast_root(self.residual_full, x0, args=(mass,), cache=self.__dict__.setdefault("_lu", {}))
        x = sol.x
        err = np.abs(self.residual_full(x, mass)).max()
        self.A = x[-1]
        return x[: self.n], x[self.n:-1].reshape(2, self.n), x[-1], err

    def right_interface(self, r):
        mid = 0.5 * (r.max() + r.min())
        i = np.where((r[:-1] > mid) & (r[1:] <= mid))[0]
        return int(i[0])

    def plateau(self, r, J, z0, side, depth=(10.0, 16.0)):
        sel = np.zeros(self.n, bool)
        for d in np.arange(depth[0], depth[1], self.h):
            sel[int(round(((z0 + side * d) % self.L) / self.h)) % self.n] = True
        rr = r[sel]
        u = J[:, sel] / rr[None, :]
        return rr.mean(), (self.nh @ u).mean(), (self.th @ u).mean()


def kinetic(theta, lam, Jn=2e-4, q=None, L=96.0, h=0.25, stencil="0"):
    """rho* and K of orientation theta (continuous form), as in fan1d.kinetic."""
    fs = CFanSlab(theta, L=L, h=h, lam=lam, q=q, stencil=stencil)
    r_s, J_s, e_s = fs.solve_static()
    c1 = fs.right_interface(r_s)
    fs.pin = (c1, r_s[c1])
    mass = r_s.sum()
    out = {}
    for sgn in (+1, -1):
        r, J, A, err = fs.solve_flux(r_s, J_s, 0.0, mass, sgn * Jn)
        z1 = fs.right_interface(r) * fs.h
        zl = (z1 - fs.L / 2) % fs.L  # left interface ~ half a period away
        out[sgn] = (fs.plateau(r, J, z1, -1)[0], err)
    rl1p, rl1m = out[1][0], out[-1][0]
    return dict(theta=theta, rho_static=fs.plateau(r_s, J_s, c1 * fs.h, -1)[0], rho_star=0.5 * (rl1p + rl1m),
                K=2 * Jn / (rl1p - rl1m), err=max(out[1][1], out[-1][1], e_s))


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
    ref = [json.loads(x) for x in open(Path(__file__).resolve().parents[1] / "data/closure/orient_G-5.5.jsonl")]
    for nrm in [(10, 1), (6, 1), (4, 1), (3, 1), (2, 1), (3, 2), (5, 4)]:
        th = float(np.arctan2(nrm[1], nrm[0]))
        o = kinetic(th, lam)
        rr = [x for x in ref if x["normal"] == list(nrm) and abs(x["Lambda"] - lam) < 1e-3]
        rs = f"rational rho* {rr[0]['rho_star']:.7f} K {rr[0]['K']:+.4f}" if rr else ""
        print(f"{nrm} theta {np.degrees(th):5.2f}: continuous rho* {o['rho_star']:.7f} K {o['K']:+.4f} err {o['err']:.0e} | {rs}", flush=True)


class CFanSlab2(CFanSlab):
    """CFanSlab with a second, tangential fan pair B (phi_l - phi_v) t, chosen so that the tangential stress
    vanishes in the half slab holding interface 1 (zero vapour u_t slope 10-18 lu outside it). The intrinsic
    slip then appears as uniform velocities on each side of interface 1, as on a drop."""

    def __init__(self, theta, **kw):
        super().__init__(theta, **kw)
        self.B = 0.0
        self.Jt = 0.0

    def force(self, r):
        return super().force(r) + self.B * self.phi[None, :] * self.th[:, None]

    def slope_weights(self, z1, d0=10.0, d1=18.0):
        dz = ((self.z - z1) + self.L / 2) % self.L - self.L / 2
        sel = (dz > d0) & (dz < d1)
        X = np.c_[np.ones(sel.sum()), dz[sel]]
        w = np.zeros(self.n)
        w[sel] = np.linalg.pinv(X)[1]
        return w

    def residual2(self, x, mass):
        n = self.n
        self.B = x[-1]
        y = x[:-1]
        res = self.residual_full(y, mass)
        J = y[n:3 * n].reshape(2, n)
        return np.concatenate([res, [self.ws @ (self.th @ J)]])

    def solve2(self, r0, J0, A0, B0, mass, Jn, Jt):
        self.Jn, self.Jt = Jn, Jt
        x0 = np.concatenate([r0, J0.ravel(), [A0, B0]])
        sol = fast_root(self.residual2, x0, args=(mass,), cache=self.__dict__.setdefault("_lu", {}))
        x = sol.x
        err = np.abs(self.residual2(x, mass)).max()
        self.A, self.B = x[-2], x[-1]
        return x[: self.n], x[self.n:3 * self.n].reshape(2, self.n), x[-2], x[-1], err


class CFanSlab3(CFanSlab2):
    """CFanSlab2 with a third, tangential force C (psi_1 - psi_v) t, psi_1 a narrow bump at interface 1: it absorbs
    the O(1) inertial momentum-flux jump j_n * slip at the interface, so that BOTH bulks next to interface 1 are
    shear-free (liquid slope 10-18 lu inside and vapour slope 10-18 lu outside both zero). On a drop that jump is of
    second order in the anisotropy and is carried by the outer flow; in the flat family it would otherwise put an
    O(1) shear into one bulk, which the curvature expansion turns into z-dependent first-order sources."""

    def __init__(self, theta, **kw):
        super().__init__(theta, **kw)
        self.C = 0.0
        self.psi1 = np.zeros(self.n)

    def set_interface(self, z1, width=1.0):
        d = (self.z - z1 + self.L / 2) % self.L - self.L / 2
        g1 = np.exp(-0.5 * (d / width) ** 2); g1 /= g1.sum()
        dv = (self.z - 0.0 + self.L / 2) % self.L - self.L / 2
        gv = np.exp(-0.5 * (dv / 3.0) ** 2); gv /= gv.sum()
        self.psi1 = g1 - gv
        self.ws_l = self.slope_weights(z1, -18.0, -10.0)

    def force(self, r):
        return super().force(r) + self.C * self.psi1[None, :] * self.th[:, None]

    def residual3(self, x, mass):
        n = self.n
        self.C = x[-1]
        y = x[:-1]
        res = self.residual2(y, mass)
        J = y[n:3 * n].reshape(2, n)
        return np.concatenate([res, [self.ws_l @ (self.th @ J)]])

    def solve2(self, r0, J0, A0, B0, mass, Jn, Jt):
        self.Jn, self.Jt = Jn, Jt
        x0 = np.concatenate([r0, J0.ravel(), [A0, B0, self.C]])
        sol = fast_root(self.residual3, x0, args=(mass,), cache=self.__dict__.setdefault("_lu", {}))
        x = sol.x
        err = np.abs(self.residual3(x, mass)).max()
        self.A, self.B, self.C = x[-3], x[-2], x[-1]
        return x[: self.n], x[self.n:3 * self.n].reshape(2, self.n), x[-3], x[-2], err
