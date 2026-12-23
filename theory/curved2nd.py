"""Curved interfaces at second order in the curvature kappa = 1/R (extends theory/curved.py).

Along the lattice line x0 + j e from a node at distance phi0 from the circle and polar angle theta0 (c = n.e,
p = t.e), the exact distance and angle are, to O(kappa^2),
    phi   = phi0 + j c + kappa j^2 p^2 / 2 - kappa^2 (j^2 p^2 / 2)(phi0 + j c),
    theta = theta0 + kappa j p - kappa^2 j p (phi0 + j c).
For a field g(phi, theta), the O(kappa^2) part of g along the line is
    -(j^2 p^2/2)[phi g_phi] - j p [phi g_theta] + (j^4 p^4/8) g_phiphi + (j^3 p^3/2) g_phitheta + (j^2 p^2/2) g_thetatheta,
all evaluated at phi0 + j c (phi multiplies before the shift). An operator f(D) = sum_j f_j e^{ijx} (x = k c) maps
sum_j f_j j^m h(phi0 + j c) to (-i d/dx)^m f (x) h^(k). The force stencil gets the same expansion with j = 1.

Pieces of the O(kappa^2) source (per unit kappa^2), all in the rows of curved.Curved.core:
  S2op  : second-order operator on the local fields of the O(1) family,
  S1F1  : first-order operator on the local-field change due to the first-order stencil force F1,
  S0F2  : flat operator on the local-field change due to the second-order stencil force F2.
C2[P0] = S2op + S1F1 + S0F2 is checked against the residual of a bent lattice field (check_bruteforce).
"""
import numpy as np
import sympy as sp

import curved
from flat1d import G, psi

_x, _lam = sp.symbols("x lam")
_c, _s = sp.cos(_x / 2), sp.sin(_x / 2)
_den = _c**2 + 4 * _lam * _s**2
_F = {"ma": _c**2 / _den, "mb": -2 * sp.I * _s * _c / _den, "ta": sp.I * _s * _c / _den, "tb": 2 * _s**2 / _den}
FD = {k: [sp.lambdify((_x, _lam), sp.diff(v, _x, m), "numpy") for m in range(5)] for k, v in _F.items()}


def fder(which, m, x, lam):
    v = FD[which][m](x, lam)
    return np.broadcast_to(np.asarray(v, dtype=complex), x.shape).copy()


class Curved2(curved.Curved):
    # ---------- O(1) family with second theta-derivatives ----------
    def family_full(self, Jn0, Ufun=None, use2=True):
        th0 = self.theta
        if use2:
            fs0, r0, J0, e0 = self.member2(th0, Jn0=Jn0, Ul=Ufun(th0) if Ufun else 0.0)
        else:
            fs0, r0, J0, e0 = self.member(th0, Jn0=Jn0)
        rl0 = self.plateau_l(fs0, r0)
        z0 = self.ze1(fs0, r0)
        mem = {0: dict(r=r0, J=J0)}
        errs = [e0]
        for sgn in (+1, -1):
            th = th0 + sgn * self.dth
            if use2:
                fs, r, J, e = self.member2(th, rho_target=rl0, Ul=Ufun(th) if Ufun else 0.0)
            else:
                fs, r, J, e = self.member(th, rho_target=rl0)
            d = z0 - self.ze1(fs, r)
            m = np.exp(1j * fs.kk * (-d))
            sh = lambda f: np.fft.ifft(np.fft.fft(f) * m).real  # noqa: E731
            F = fs.force(r)   # the member's own (rotated) stencil
            mem[sgn] = dict(r=sh(r), J=np.array([sh(J[0]), sh(J[1])]), F=np.array([sh(F[0]), sh(F[1])]))
            errs.append(e)
        self.fs, self.r0, self.J0, self.z0 = fs0, r0, J0, z0
        self.mem = mem
        self.F0 = fs0.force(r0)
        mem[0]["F"] = self.F0
        h = self.dth
        self.dr = (mem[1]["r"] - mem[-1]["r"]) / (2 * h)
        self.dJ = (mem[1]["J"] - mem[-1]["J"]) / (2 * h)
        self.dF = (mem[1]["F"] - mem[-1]["F"]) / (2 * h)
        self.family_err = max(errs)
        return self

    def phi(self):
        """Distance from the circle, phi = z - z0, near interface 1; smoothly tapered to zero beyond 32 lu so that the
        periodic slab carries no jump (interface 2 sits at phi = +-L/2). Sources are windowed well inside 32 lu."""
        z = self.fs.z
        ph = ((z - self.z0) + self.L / 2) % self.L - self.L / 2
        a, b = 0.25 * self.L, 0.375 * self.L
        w = np.where(np.abs(ph) < a, 1.0, 0.5 * (1 + np.cos(np.pi * np.clip((np.abs(ph) - a) / (b - a), 0, 1))))
        return ph * w

    # ---------- stencil force corrections ----------
    def force_corr(self, rs, order):
        """F1 (order 1) or F2 (order 2) stencil correction at theta0 from the density at (theta0 - h, theta0, theta0 + h)."""
        fs = self.fs
        h = self.dth
        ik = 1j * fs.kk
        ph = self.phi()
        ps = {k: psi(v) for k, v in rs.items()}
        p0 = ps[0]
        pt = (ps[1] - ps[-1]) / (2 * h)
        ptt = (ps[1] - 2 * p0 + ps[-1]) / h**2
        P0, Pt, Ptt = np.fft.fft(p0), np.fft.fft(pt), np.fft.fft(ptt)
        acc = np.zeros((2, fs.n))
        th = fs.th
        for (e, w), m in zip(fs.stencil, fs.st_shift):
            p = th @ e
            if order == 1:
                v = np.fft.ifft(m * (p**2 / 2 * ik * P0 + p * Pt)).real
            else:
                c = e @ fs.nh
                # phi at the shifted point = phi0 + c: multiply by phi before shifting
                ps_phi = np.fft.ifft(ik * P0).real
                h1 = np.fft.fft(ph * ps_phi); h2 = np.fft.fft(ph * pt)
                v = np.fft.ifft(m * (-(p**2) / 2 * h1 - p * h2 + p**4 / 8 * ik**2 * P0 + p**3 / 2 * ik * Pt + p**2 / 2 * Ptt)).real
            acc += w * e[:, None] * v[None, :]
        return -G * p0 * acc

    # ---------- operator pieces ----------
    def op(self, fields, order):
        """Order-1 or order-2 link-operator part, given local-field sources at (theta0 - h, theta0, theta0 + h):
        fields[k] = (r, J, F) for k in (-1, 0, 1). Returns rows like core()."""
        fs = self.fs
        h = self.dth
        ik = 1j * fs.kk
        ph = self.phi()
        mom = np.zeros((2, fs.n), complex)
        mas = np.zeros(fs.n, complex)
        for i in range(9):
            e = fs.E[i]
            p = fs.th @ e
            if (e @ e) == 0:
                continue
            x = fs.kk * fs.cs[i]
            loc = {k: self.local_fields(*fields[k], i) for k in (-1, 0, 1)}
            terms = {}
            for which, idx in (("ma", 0), ("mb", 1), ("ta", 0), ("tb", 1)):
                g0, gp, gm = loc[0][idx], loc[1][idx], loc[-1][idx]
                gt = (gp - gm) / (2 * h)
                gtt = (gp - 2 * g0 + gm) / h**2
                Gh, Gt, Gtt = np.fft.fft(g0), np.fft.fft(gt), np.fft.fft(gtt)
                f1, f2 = fder(which, 1, x, self.lam), fder(which, 2, x, self.lam)
                if order == 1:
                    terms[which] = -(p**2) / 2 * f2 * ik * Gh - 1j * p * f1 * Gt
                else:
                    f3, f4 = fder(which, 3, x, self.lam), fder(which, 4, x, self.lam)
                    gphi = np.fft.ifft(ik * Gh).real
                    H1, H2 = np.fft.fft(ph * gphi), np.fft.fft(ph * gt)
                    terms[which] = (p**2 / 2 * f2 * H1 + 1j * p * f1 * H2 + p**4 / 8 * f4 * ik**2 * Gh
                                    + 1j * p**3 / 2 * f3 * ik * Gt - p**2 / 2 * f2 * Gtt)
            mom += fs.W[i] * e[:, None] * (terms["ma"] + terms["mb"])[None, :]
            mas += fs.W[i] * (terms["ta"] + terms["tb"])
        return np.concatenate([np.fft.ifft(mas).real, np.fft.ifft(mom, axis=1).real.ravel()])

    def core_lin_F(self, r, J, F, dF):
        """Flat operator on the local-field change from a force change dF (local fields are linear in F)."""
        return self.core(r, J, F + dF) - self.core(r, J, F)

    def source_orders(self):
        """C1[P0] and C2[P0] (unwindowed), per unit kappa and kappa^2."""
        mem = self.mem
        rs = {k: mem[k]["r"] for k in (-1, 0, 1)}
        fields = {k: (mem[k]["r"], mem[k]["J"], mem[k]["F"]) for k in (-1, 0, 1)}
        F1 = self.force_corr(rs, 1)
        r0, J0, F0 = mem[0]["r"], mem[0]["J"], mem[0]["F"]
        C1 = self.op(fields, 1) + self.core_lin_F(r0, J0, F0, F1)
        F2 = self.force_corr(rs, 2)
        S2op = self.op(fields, 2)
        S0F2 = self.core_lin_F(r0, J0, F0, F2)
        # first-order operator on the F1-induced local-field change: needs F1 as a function of theta.
        # F1(theta0 +- h) is obtained from the same formula with the tangent and members rotated: use the
        # family derivative of F1 by evaluating force_corr on shifted density triples (second-order accurate).
        F1p = self._F1_at(+1)
        F1n = self._F1_at(-1)
        fieldsF = {0: (r0, J0, F0 + F1), 1: (mem[1]["r"], mem[1]["J"], mem[1]["F"] + F1p),
                   -1: (mem[-1]["r"], mem[-1]["J"], mem[-1]["F"] + F1n)}
        S1F1 = self.op(fieldsF, 1) - self.op(fields, 1)
        return C1, S2op + S1F1 + S0F2, dict(S2op=S2op, S1F1=S1F1, S0F2=S0F2, F1=F1, F2=F2)

    def _F1_at(self, sgn):
        """F1 at theta0 + sgn h: psi derivatives from the quadratic (in theta) interpolation of the family, tangent rotated."""
        fs = self.fs
        h = self.dth
        ik = 1j * fs.kk
        mem = self.mem
        r0, rp, rm = mem[0]["r"], mem[1]["r"], mem[-1]["r"]
        pr = psi(rp) if sgn > 0 else psi(rm)
        pt = (psi(rp) - psi(rm)) / (2 * h) + sgn * h * (psi(rp) - 2 * psi(r0) + psi(rm)) / h**2
        th = np.array([-np.sin(self.theta + sgn * h), np.cos(self.theta + sgn * h)])
        P0, Pt = np.fft.fft(pr), np.fft.fft(pt)
        acc = np.zeros((2, fs.n))
        for (e, w), m in zip(fs.stencil, fs.st_shift):
            p = th @ e
            # the shift multiplier must use the rotated normal
            c = e @ np.array([np.cos(self.theta + sgn * h), np.sin(self.theta + sgn * h)])
            mm = np.exp(1j * fs.kk * c)
            acc += w * e[:, None] * np.fft.ifft(mm * (p**2 / 2 * ik * P0 + p * Pt)).real[None, :]
        return -G * pr * acc


def check_bruteforce(deg=9.07, lam=0.25, Rs=(100.0, 200.0, 400.0), offsets=(-3, -1, 0, 1, 3)):
    """Residual of a lattice field bent onto a circle (Lambda = 1/4: link operators reach one neighbour) against
    kappa C1 + kappa^2 C2. Prints R^2 (resid - C1/R) and C2 at nodes on the normal ray."""
    q = 2 * lam
    th0 = np.radians(deg)
    cv = Curved2(th0, lam, q=q).family_full(Jn0=0.0, use2=False)
    fs = cv.fs
    n = fs.n
    C1, C2, parts = cv.source_orders()
    mem = cv.mem
    h = cv.dth
    dr, d2r = (mem[1]["r"] - mem[-1]["r"]) / (2 * h), (mem[1]["r"] - 2 * mem[0]["r"] + mem[-1]["r"]) / h**2
    dJ, d2J = (mem[1]["J"] - mem[-1]["J"]) / (2 * h), (mem[1]["J"] - 2 * mem[0]["J"] + mem[-1]["J"]) / h**2
    z0 = cv.z0

    def interp(f, phi):
        Fh = np.fft.fft(f)
        return (np.real(np.exp(1j * np.outer(np.atleast_1d(phi), fs.kk)) @ Fh) / fs.n)[0]

    nh = np.array([np.cos(th0), np.sin(th0)])

    def fields_at(x, R, flat=None):
        if flat is None:
            y = x - CEN[0]
            rr = np.linalg.norm(y); th = np.arctan2(y[1], y[0]); phi = rr - R + z0; d = th - th0
        else:  # straight interface through the reference node: same phi there, same lattice sampling
            xref, phiref = flat; phi = phiref + nh @ (x - xref); d = 0.0
        r = interp(mem[0]["r"], phi) + d * interp(dr, phi) + d * d / 2 * interp(d2r, phi)
        J = np.array([interp(mem[0]["J"][k], phi) + d * interp(dJ[k], phi) + d * d / 2 * interp(d2J[k], phi) for k in range(2)])
        return r, J

    def force_curved(x, R, flat):
        r, _ = fields_at(x, R, flat); acc = np.zeros(2)
        for e, w in fs.stencil:
            acc += w * e * psi(fields_at(x + e, R, flat)[0])
        return -G * psi(r) * acc

    def ab(y, i, R, flat):
        r, J = fields_at(y, R, flat); F = force_curved(y, R, flat); e = fs.E[i]
        eJ, eF = e @ J, e @ F; u = q * J / r
        return 3 * (eF + eJ), r + (9 * eJ * eF - 3 * J @ F) / r * lam + r * (4.5 * (e @ u) ** 2 - 1.5 * u @ u)

    def resid(x, R, flat=None):
        mom = np.zeros(2); mas = 0.0
        for i in range(9):
            e = fs.E[i]; a0, b0 = ab(x, i, R, flat); ap, bp = ab(x + e, i, R, flat); am, bm = ab(x - e, i, R, flat)
            mom += fs.W[i] * e * ((2 * a0 + ap + am) / 4 - (bp - bm) / 2); mas += fs.W[i] * ((ap - am) / 4 + (2 * b0 - bp - bm) / 2)
        return np.array([mas, *(mom - fields_at(x, R, flat)[1])])

    out = {}
    CEN = [np.zeros(2)]
    for d in offsets:
        rows = []
        for R in Rs:
            x = np.round((R + d) * nh); CEN[0] = x - (R + d) * nh; phi = d + z0   # node exactly on the ray theta0
            res = resid(x, R) - resid(x, R, flat=(x, phi))
            c1 = np.array([interp(C1[k * n:(k + 1) * n], phi) for k in range(3)])
            c2 = np.array([interp(C2[k * n:(k + 1) * n], phi) for k in range(3)])
            rows.append((R, R**2 * (res - c1 / R), c2, R * res, c1))
        out[d] = rows
        for R, e2, c2, r1, c1 in rows:
            print(f"deg {deg} off {d:+d} R {R:5.0f}: R^2(resid - C1/R) {np.round(e2, 5)} | C2 {np.round(c2, 5)} | R resid {np.round(r1, 5)} C1 {np.round(c1, 5)}", flush=True)
        (Ra, ea, _, _, _), (Rb, eb, _, _, _) = rows[-2], rows[-1]
        rich = (Rb * eb - Ra * ea) / (Rb - Ra)
        print(f"   Richardson (R {Ra:.0f},{Rb:.0f}) -> {np.round(rich, 5)}  vs C2 {np.round(rows[-1][2], 5)}", flush=True)
    return out


if __name__ == "__main__":
    import sys
    check_bruteforce(float(sys.argv[1]) if len(sys.argv) > 1 else 9.07)


def member2_exact(self, theta, rho_target=None, Jn0=0.0, Ul=0.0, iters=4):
    """curved.Curved.member2 with the targets (liquid plateau and/or liquid tangential velocity) met to round-off by
    Newton iteration (the original single linear-interpolation step leaves O(1e-6) errors, which second theta-differences
    amplify by 1/h^2)."""
    import cflat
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
        return np.array([r[sel].mean(), (fs.th @ (self.q * J[:, sel] / r[sel])).mean()])

    base = fs.solve2(r_s, J_s, 0.0, 0.0, mass, Jn0 if rho_target is None else 0.0, 0.0)
    o0 = obs(base[0], base[1])
    sn = fs.solve2(base[0], base[1], base[2], base[3], mass, (Jn0 if rho_target is None else 0.0) + 1e-3, 0.0)
    st = fs.solve2(base[0], base[1], base[2], base[3], mass, Jn0 if rho_target is None else 0.0, 1e-2)
    on, ot = obs(sn[0], sn[1]), obs(st[0], st[1])
    Mx = np.c_[(on - o0) / 1e-3, (ot - o0) / 1e-2]
    x = np.array([Jn0 if rho_target is None else 0.0, 0.0]); cur = base; o = o0
    for _ in range(iters):
        if rho_target is None:
            dJt = (Ul - o[1]) / Mx[1, 1]; x = x + np.array([0.0, dJt])
        else:
            x = x + np.linalg.solve(Mx, np.array([rho_target, Ul]) - o)
        cur = fs.solve2(cur[0], cur[1], cur[2], cur[3], mass, x[0], x[1])
        o = obs(cur[0], cur[1])
    r, J, A, B, err = cur
    self.member_target_err = float(np.abs(o - np.array([rho_target if rho_target is not None else o[0], Ul])).max())
    return fs, r, J, err


Curved2.member2 = member2_exact
