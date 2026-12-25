"""Curved interfaces at first order in the curvature: the inner problem of a large drop (step 2).

Exact steady equations (Prop. 1) at a node x0 near the interface of a drop of radius R = 1/kappa, with fields
P(phi, theta) (phi: distance from the circle, theta: polar angle). Every term is an operator f(D_i) acting along
the lattice line x0 + j e_i, on which
    phi = phi0 + j c_i + j^2 kappa (t.e_i)^2 / 2,     theta = theta0 + j kappa (t.e_i)       (c_i = n.e_i).
With f(x) = sum_j f_j e^{ijx} (x = k c_i in Fourier), to first order in kappa
    f(D) g  ->  f(x) g^ + kappa [ -(t.e)^2/2 f''(x) (ik) g^  -  i (t.e) f'(x) (d_theta g)^ ],
and the force stencil gets dF = -G psi sum_k W_k e_k [ (t.e_k)^2/2 d_phi + (t.e_k) d_theta ] psi(phi + c_k).
Cartesian components are used throughout, so d_theta of the flat family includes the rotation of vectors.

O(1) family P0(phi; theta): flat steady states with the drop's through-flux, i.e. with the common liquid state
(theory/cflat.py, CFanSlab), aligned on the equimolar surface. O(kappa): L P1 = -C, with C applied in a window
around interface 1 only; extra unknown amplitudes (net normal force, tangential forces, mass source, placed in
the bulk centres) absorb what a periodic slab cannot hold (Laplace force, radial spreading).
Outputs at interface 1 (bulk fields extrapolated linearly to the equimolar surface, per unit kappa):
d rho_l, d rho_v, d J_n (liquid and vapour sides), and the Laplace check d p_l - d p_v = sigma.
"""
import numpy as np

import cflat
from flat1d import G, Flat, psi


def dpdrho(r, g=G):
    return 1 / 3 + g / 3 * (1 - np.exp(-r)) * np.exp(-r)


class Curved:
    def __init__(self, theta, lam, q=None, L=128.0, h=0.25, stencil="0", win=22.0, taper=4.0, dth=2e-3, zero_flux=True):
        self.zero_flux = zero_flux
        self.theta, self.lam, self.q, self.L, self.h, self.stencil = theta, lam, q, L, h, stencil
        self.win, self.taper, self.dth = win, taper, dth

    # ---------- O(1) family ----------
    def member(self, theta, rho_target=None, Jn0=0.0):
        fs = cflat.CFanSlab(theta, L=self.L, h=self.h, lam=self.lam, q=self.q, stencil=self.stencil)
        U = self.Ufun(theta) if getattr(self, "Ufun", None) else 0.0
        fs.Jt = U * 0.5 * (fs.rho_l + fs.rho_v) / self.q  # uniform tangential translation U
        r_s, J_s, e = fs.solve_static()
        c1 = fs.right_interface(r_s)
        fs.pin = (c1, r_s[c1])
        mass = r_s.sum()
        if rho_target is None:
            r, J, A, err = fs.solve_flux(r_s, J_s, 0.0, mass, Jn0)
        else:  # flux such that the liquid plateau next to interface 1 equals rho_target (linear in Jn)
            pts = []
            for Jn in (0.0, 1e-3):
                r, J, A, err = fs.solve_flux(r_s, J_s, 0.0, mass, Jn)
                pts.append((Jn, self.plateau_l(fs, r)))
            (j0, p0), (j1, p1) = pts
            Jn = j0 + (rho_target - p0) * (j1 - j0) / (p1 - p0)
            r, J, A, err = fs.solve_flux(r, J, A, mass, Jn)
        return fs, r, J, err

    def ze1(self, fs, r):
        """Equimolar position of interface 1 (between the liquid centre L/2 and the vapour centre L)."""
        i0, i1 = int(self.L / 2 / self.h), fs.n
        z = fs.z[i0:i1]
        rr = r[i0:i1]
        rl, rv = rr[: int(4 / self.h)].mean(), rr[-int(4 / self.h):].mean()
        # the rectangle sum covers [z0 - h/2, z_end + h/2], so the liquid column starts half a cell before z[0]
        # (without the h/2 the position came out 0.125 too far out at h = 0.25; corrected 2026-12-23)
        return z[0] - 0.5 * self.h + (rr.sum() * self.h - rv * (z[-1] + self.h - z[0])) / (rl - rv)

    def plateau_l(self, fs, r):
        z1 = self.ze1(fs, r)
        sel = (fs.z > z1 - 16) & (fs.z < z1 - 10)
        return r[sel].mean()

    def member2(self, theta, rho_target=None, Jn0=0.0, Ul=0.0):
        """Zero-shear member: liquid velocity next to interface 1 = Ul (tangential), liquid plateau = rho_target
        (or through-flux Jn0). Targets reached by linear interpolation in (Jn, Jt)."""
        cls = cflat.CFanSlab3 if getattr(self, "fam3", False) else cflat.CFanSlab2
        fs = cls(theta, L=self.L, h=self.h, lam=self.lam, q=self.q, stencil=self.stencil)
        r_s, J_s, e = fs.solve_static()
        c1 = fs.right_interface(r_s)
        fs.pin = (c1, r_s[c1])
        fs.ws = fs.slope_weights(c1 * fs.h)
        if hasattr(fs, "set_interface"):
            fs.set_interface(c1 * fs.h)
        mass = r_s.sum()

        def obs(r, J):
            z1 = self.ze1(fs, r)
            sel = (fs.z > z1 - 16) & (fs.z < z1 - 10)
            return r[sel].mean(), (fs.th @ (self.q * J[:, sel] / r[sel])).mean()

        base = fs.solve2(r_s, J_s, 0.0, 0.0, mass, Jn0 if rho_target is None else 0.0, 0.0)
        o0 = obs(base[0], base[1])
        if rho_target is None:
            pts = {"t": fs.solve2(base[0], base[1], base[2], base[3], mass, Jn0, 1e-2)}
            ot = obs(pts["t"][0], pts["t"][1])
            Jt = 1e-2 * (Ul - o0[1]) / (ot[1] - o0[1])
            r, J, A, B, err = fs.solve2(base[0], base[1], base[2], base[3], mass, Jn0, Jt)
        else:
            sn = fs.solve2(base[0], base[1], base[2], base[3], mass, 1e-3, 0.0)
            st = fs.solve2(base[0], base[1], base[2], base[3], mass, 0.0, 1e-2)
            on, ot = obs(sn[0], sn[1]), obs(st[0], st[1])
            Mx = np.array([[(on[0] - o0[0]) / 1e-3, (ot[0] - o0[0]) / 1e-2], [(on[1] - o0[1]) / 1e-3, (ot[1] - o0[1]) / 1e-2]])
            Jn, Jt = np.linalg.solve(Mx, [rho_target - o0[0], Ul - o0[1]])
            r, J, A, B, err = fs.solve2(base[0], base[1], base[2], base[3], mass, Jn, Jt)
        return fs, r, J, err

    def family2(self, Jn0, Ufun):
        """Zero-shear family carrying the drop's liquid tangential velocity Ufun(theta)."""
        th0 = self.theta
        fs0, r0, J0, e0 = self.member2(th0, Jn0=Jn0, Ul=Ufun(th0))
        rl0 = self.plateau_l(fs0, r0)
        z0 = self.ze1(fs0, r0)
        out = {}
        for sgn in (+1, -1):
            fs, r, J, e = self.member2(th0 + sgn * self.dth, rho_target=rl0, Ul=Ufun(th0 + sgn * self.dth))
            d = z0 - self.ze1(fs, r)
            m = np.exp(1j * fs.kk * (-d))
            sh = lambda f: np.fft.ifft(np.fft.fft(f) * m).real  # noqa: E731
            F = fs.force(r)
            out[sgn] = dict(r=sh(r), J=np.array([sh(J[0]), sh(J[1])]), F=np.array([sh(F[0]), sh(F[1])]), err=e)
        self.fs, self.r0, self.J0, self.z0 = fs0, r0, J0, z0
        self.F0 = fs0.force(r0)
        self.dr = (out[1]["r"] - out[-1]["r"]) / (2 * self.dth)
        self.dJ = (out[1]["J"] - out[-1]["J"]) / (2 * self.dth)
        self.dF = (out[1]["F"] - out[-1]["F"]) / (2 * self.dth)
        self.family_err = max(e0, out[1]["err"], out[-1]["err"])
        return self

    def family(self, Jn0):
        th0 = self.theta
        fs0, r0, J0, e0 = self.member(th0, Jn0=Jn0)
        rl0 = self.plateau_l(fs0, r0)
        z0 = self.ze1(fs0, r0)
        out = {}
        for sgn in (+1, -1):
            fs, r, J, e = self.member(th0 + sgn * self.dth, rho_target=rl0)
            d = z0 - self.ze1(fs, r)  # align equimolar surfaces
            m = np.exp(1j * fs.kk * (-d))  # f(z - d)
            sh = lambda f: np.fft.ifft(np.fft.fft(f) * m).real  # noqa: E731
            F = fs.force(r)
            out[sgn] = dict(r=sh(r), J=np.array([sh(J[0]), sh(J[1])]), F=np.array([sh(F[0]), sh(F[1])]), err=e)
        self.fs, self.r0, self.J0, self.z0 = fs0, r0, J0, z0
        self.F0 = fs0.force(r0)
        self.dr = (out[1]["r"] - out[-1]["r"]) / (2 * self.dth)
        self.dJ = (out[1]["J"] - out[-1]["J"]) / (2 * self.dth)
        self.dF = (out[1]["F"] - out[-1]["F"]) / (2 * self.dth)
        self.family_err = max(e0, out[1]["err"], out[-1]["err"])
        return self

    # ---------- residual pieces ----------
    def local_fields(self, r, J, F, i):
        fs = self.fs
        e = fs.E[i]
        eJ, eF = e @ J, e @ F
        a = 3 * (eF + eJ)
        extra = (9 * eJ * eF - 3 * (J * F).sum(0)) / r * self.lam
        if self.q is not None:
            u = self.q * J / r
            extra = extra + r * (4.5 * (e @ u) ** 2 - 1.5 * (u**2).sum(0))
        return a, r + extra

    def core(self, r, J, F=None):
        """Raw mass and momentum rows (no constraint rows), with an optional force override."""
        fs = self.fs
        F = fs.force(r) if F is None else F
        mom = np.zeros((2, fs.n), complex)
        mas = np.zeros(fs.n, complex)
        for i in range(9):
            a, b = self.local_fields(r, J, F, i)
            A, B = np.fft.fft(a), np.fft.fft(b)
            c, s, den = fs.c[i], fs.s[i], fs.den[i]
            mom += fs.W[i] * fs.E[i][:, None] * ((c**2 * A - 2j * s * c * B) / den)[None, :]
            mas += fs.W[i] * (1j * s * (c * A - 2j * s * B) / den)
        mom -= np.fft.fft(J, axis=1)
        return np.concatenate([np.fft.ifft(mas).real, np.fft.ifft(mom, axis=1).real.ravel()])

    def fx(self, i, which, x):
        lam = self.lam
        c, s = np.cos(x / 2), np.sin(x / 2)
        den = c**2 + 4 * lam * s**2
        return {"ma": c**2 / den, "mb": -2j * s * c / den, "ta": 1j * s * c / den, "tb": 2 * s**2 / den}[which]

    def deriv(self, i, which, x, hx=1e-4):
        f = lambda y: self.fx(i, which, y)  # noqa: E731
        f1 = (f(x + hx) - f(x - hx)) / (2 * hx)
        f2 = (f(x + hx) - 2 * f(x) + f(x - hx)) / hx**2
        return f1, f2

    def window(self):
        z = self.fs.z
        d = np.abs(((z - self.z0) + self.L / 2) % self.L - self.L / 2)
        w = np.ones_like(z)
        t = (d - self.win) / self.taper
        w[d > self.win] = 0.5 * (1 + np.cos(np.pi * np.clip(t[d > self.win], 0, 1)))
        return w

    def source(self):
        """Curvature source C (per unit kappa), windowed: rows as in core()."""
        fs = self.fs
        r, J, F = self.r0, self.J0, self.F0
        th = fs.th  # unit tangent (counter-clockwise)
        ik = 1j * fs.kk
        mom = np.zeros((2, fs.n), complex)
        mas = np.zeros(fs.n, complex)
        for i in range(9):
            e = fs.E[i]
            p = th @ e
            if p == 0 and (e @ e) == 0:
                continue
            x = fs.kk * fs.cs[i]
            a, b = self.local_fields(r, J, F, i)
            # theta derivatives of the local fields along the aligned family (finite differences)
            ap, bp = self.local_fields(r + self.dth * self.dr, J + self.dth * self.dJ, F + self.dth * self.dF, i)
            am, bm = self.local_fields(r - self.dth * self.dr, J - self.dth * self.dJ, F - self.dth * self.dF, i)
            da, db = (ap - am) / (2 * self.dth), (bp - bm) / (2 * self.dth)
            A, B, dA, dB = (np.fft.fft(v) for v in (a, b, da, db))
            terms = {}
            for which, Gh, dGh in (("ma", A, dA), ("mb", B, dB), ("ta", A, dA), ("tb", B, dB)):
                f1, f2 = self.deriv(i, which, x)
                terms[which] = -(p**2) / 2 * f2 * ik * Gh - 1j * p * f1 * dGh
            mom += fs.W[i] * e[:, None] * (terms["ma"] + terms["mb"])[None, :]
            mas += fs.W[i] * (terms["ta"] + terms["tb"])
        C = np.concatenate([np.fft.ifft(mas).real, np.fft.ifft(mom, axis=1).real.ravel()])
        # force stencil correction dF, entering through the local fields (linear in F)
        ps = psi(r)
        dps = (1 - np.exp(-r)) * 0 + np.exp(-r)  # psi'
        acc = np.zeros((2, fs.n))
        Pf = np.fft.fft(ps)
        dPth = np.fft.fft(dps * self.dr)
        for (e, w), m in zip(fs.stencil, fs.st_shift):
            p = th @ e
            sh_dphi = np.fft.ifft(Pf * m * ik).real
            sh_dth = np.fft.ifft(dPth * m).real
            acc += w * e[:, None] * (p**2 / 2 * sh_dphi + p * sh_dth)[None, :]
        dF = -G * ps * acc
        if hasattr(fs, "A"):
            pass
        eps = 1e-6
        C += (self.core(r, J, F + eps * dF) - self.core(r, J, F)) / eps
        w = self.window()
        return C * np.concatenate([w, w, w])

    # ---------- linear O(kappa) problem ----------
    def jacobian(self, eps=1e-7):
        fs = self.fs
        n = fs.n
        x0 = np.concatenate([self.r0, self.J0.ravel()])
        F0full = lambda x: self.core(x[:n], x[n:].reshape(2, n))  # noqa: E731
        base = F0full(x0)
        Jm = np.zeros((3 * n, 3 * n))
        for k in range(3 * n):
            x = x0.copy()
            x[k] += eps
            Jm[:, k] = (F0full(x) - base) / eps
        self.Jm = Jm
        return Jm

    def bump(self, centre, width=3.0):
        z = self.fs.z
        d = (z - centre + self.L / 2) % self.L - self.L / 2
        g = np.exp(-0.5 * (d / width) ** 2)
        return g / (g.sum() * self.h)

    def solve(self):
        fs = self.fs
        n = fs.n
        C = self.source()
        Jm = self.Jm if hasattr(self, "Jm") else self.jacobian()
        bl, bv = self.bump(self.L / 2), self.bump(0.0)
        nh, th = fs.nh, fs.th
        cols = []
        # fan (zero net), net normal force (vapour centre), tangential forces (both centres), mass source (vapour)
        for vec, shape, row in ((nh, fs.phi / self.h, "mom"), (nh, bv, "mom"), (th, bl, "mom"), (th, bv, "mom"),
                                (None, bv, "mas"), (None, bl, "mas")):
            col = np.zeros(3 * n)
            if row == "mom":
                col[n:2 * n] = vec[0] * shape
                col[2 * n:] = vec[1] * shape
            else:
                col[:n] = shape
            cols.append(col)
        M = np.hstack([Jm, np.array(cols).T])
        # constraints: fixed mass, zero mean momentum change, pin the interface (equimolar) position
        rows, rhs = [], []
        c = np.zeros(M.shape[1]); c[:n] = 1; rows.append(c); rhs.append(0.0)
        if getattr(self, "ut_l_target", None) is None:
            for comp in range(2):
                c = np.zeros(M.shape[1]); c[n + comp * n:2 * n + comp * n] = 1; rows.append(c); rhs.append(0.0)
        else:  # zero mean normal momentum; liquid tangential velocity at the interface (extrapolated) imposed
            c = np.zeros(M.shape[1])
            for comp in range(2):
                c[n + comp * n:2 * n + comp * n] = fs.nh[comp]
            rows.append(c); rhs.append(0.0)
            c = np.zeros(M.shape[1]); w0 = self.extrap_weights(-1, which=0); rl_ = self.plateau_l(fs, self.r0)
            for comp in range(2):
                c[n + comp * n:2 * n + comp * n] = fs.th[comp] * w0 * self.q / rl_
            rows.append(c); rhs.append(self.ut_l_target)
        # equimolar position fixed: sum of r1 over the half slab containing interface 1 = 0
        c = np.zeros(M.shape[1]); i0 = int(self.L / 2 / self.h); c[i0:n] = 1; rows.append(c); rhs.append(0.0)
        # zero mean flux through interface 1 (average of the liquid- and vapour-side extrapolations)
        if self.zero_flux:
            c = np.zeros(M.shape[1])
            wl, wv = self.extrap_weights(-1), self.extrap_weights(+1)
            for comp in range(2):
                c[n + comp * n:2 * n + comp * n] = 0.5 * fs.nh[comp] * (wl + wv)
            rows.append(c); rhs.append(0.0)
        # imposed tangential shear on the liquid side: slope of u_t1 = q (t.J1)/rho_l in the liquid bulk
        if getattr(self, "shear_slope_l", None) is not None:
            c = np.zeros(M.shape[1])
            ws = self.extrap_weights(-1, which=1)
            rl = self.plateau_l(fs, self.r0)
            for comp in range(2):
                c[n + comp * n:2 * n + comp * n] = fs.th[comp] * ws * self.q / rl
            rows.append(c); rhs.append(self.shear_slope_l)
        # imposed tangential shear on the vapour side (outer matching): slope of u_t1 = q (t.J1)/rho_v
        if getattr(self, "shear_slope_v", None) is not None:
            c = np.zeros(M.shape[1])
            ws = self.extrap_weights(+1, which=1)
            zz = ((fs.z - self.z0) + self.L / 2) % self.L - self.L / 2
            rv_ = self.r0[np.argmin(np.abs(zz - 14))]
            for comp in range(2):
                c[n + comp * n:2 * n + comp * n] = fs.th[comp] * ws * self.q / rv_
            rows.append(c); rhs.append(self.shear_slope_v)
        Mfull = np.vstack([M, np.array(rows)])
        b = np.concatenate([-C, rhs])
        sol, *_ = np.linalg.lstsq(Mfull, b, rcond=None)
        resid = np.abs(Mfull @ sol - b).max()
        r1, J1 = sol[:n], sol[n:3 * n].reshape(2, n)
        self.r1, self.J1, self.amps, self.lin_resid = r1, J1, sol[3 * n:], resid
        return self.measure()

    def extrap_weights(self, side, d0=None, d1=None, which=0):
        d0 = getattr(self, 'ext_d0', 10.0) if d0 is None else d0; d1 = getattr(self, 'ext_d1', 18.0) if d1 is None else d1
        z = self.fs.z
        dz = ((z - self.z0) + self.L / 2) % self.L - self.L / 2
        sel = (side * dz > d0) & (side * dz < d1)
        X = np.c_[np.ones(sel.sum()), dz[sel]]
        w = np.zeros(len(z))
        w[sel] = np.linalg.pinv(X)[which]
        return w

    def extrap(self, f, side, d0=None, d1=None):
        d0 = getattr(self, 'ext_d0', 10.0) if d0 is None else d0; d1 = getattr(self, 'ext_d1', 18.0) if d1 is None else d1
        z = self.fs.z
        dz = ((z - self.z0) + self.L / 2) % self.L - self.L / 2
        sel = (side * dz > d0) & (side * dz < d1)
        p = np.polyfit(dz[sel], f[sel], 1)
        return p[1], p[0]

    def measure(self):
        fs = self.fs
        r1, J1 = self.r1, self.J1
        jn = fs.nh @ J1
        dl, sl = self.extrap(r1, -1)
        dv, sv = self.extrap(r1, +1)
        jl, gl = self.extrap(jn, -1)
        jv, gv = self.extrap(jn, +1)
        rl, rv = self.plateau_l(fs, self.r0), None
        cl2 = dpdrho(self.r0[(np.abs(((fs.z - self.z0) + self.L / 2) % self.L - self.L / 2 + 14)).argmin()])
        zz = ((fs.z - self.z0) + self.L / 2) % self.L - self.L / 2
        rvap = self.r0[np.argmin(np.abs(zz - 14))]
        cv2 = dpdrho(rvap)
        jt = fs.th @ J1
        utl_s = self.extrap(jt, -1)[1] * self.q / self.plateau_l(fs, self.r0)
        self.ut1_l0 = self.extrap(jt, -1)[0] * self.q / self.plateau_l(fs, self.r0)
        zz = ((fs.z - self.z0) + self.L / 2) % self.L - self.L / 2
        rv0 = self.r0[np.argmin(np.abs(zz - 14))]
        utv_s = self.extrap(jt, +1)[1] * self.q / rv0
        self.ut1_v0 = self.extrap(jt, +1)[0] * self.q / rv0
        return dict(theta=self.theta, ut1_l0=self.ut1_l0, ut1_v0=self.ut1_v0, ut_slope_l=utl_s, ut_slope_v=utv_s, rho_v0=rv0, d_rho_l=dl, d_rho_v=dv, slope_l=sl, slope_v=sv, dJn_l=jl, dJn_v=jv,
                    dJn_slope_l=gl, dJn_slope_v=gv, laplace=cl2 * dl - cv2 * dv, dp_v=cv2 * dv,
                    lin_resid=self.lin_resid, family_err=self.family_err, amps=self.amps.tolist())


if __name__ == "__main__":
    import sys

    th = float(sys.argv[1]) if len(sys.argv) > 1 else np.arctan2(1, 2) + 0.0123
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    cv = Curved(th, lam, L=128.0, h=0.25).family(Jn0=0.0)
    print("family err", cv.family_err, flush=True)
    out = cv.solve()
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()})
