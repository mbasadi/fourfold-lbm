"""Flat steady interfaces of arbitrary (real) orientation on the D3Q19 lattice: 3D continuous-shift form of
theory/cflat.py (fields on a spectral grid in the normal coordinate, link shifts c_i = n.e_i real).

CSlab3: periodic slab with two interfaces; interface 1 has the liquid on its low side and outward normal +n.
Unknowns: rho, J (3 components), and external force amplitudes
   A  (phi_l - phi_v) n          normal fan pair (supplies the pressure difference when a through-flux is imposed)
   B_a (phi_l - phi_v) t_a       tangential pair, a = 1, 2: zero vapour shear 10-18 lu outside interface 1
   C_a (psi_1 - psi_v) t_a       tangential force localized at interface 1: zero liquid shear 10-18 lu inside
so that both bulks next to interface 1 are shear-free (as next to a drop at order one; cf. cflat.CFanSlab3).
Conditions: total mass; mean normal flux Jn; liquid tangential velocity (vector) = Ut (plateau 10-16 lu inside);
interface pinned (density at one node).
stress3(): link-spread lattice stress (kinetic + bond), as theory/cmoment.py, with P_tt the mean of the two tangential
diagonal components; tension = excess of P_nn - P_tt (theory/layer_moment.excess_moment)."""
import numpy as np
from cflat import fast_root

from flat1d import E3, G, RHO_L, RHO_V, W3, Flat, psi
import layer_moment as lm


def tangents(n):
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return t1, t2


class CSlab3(Flat):
    def __init__(self, n, L=96.0, h=0.25, lam=0.25, q=None, g=G, rho_l=RHO_L, rho_v=RHO_V, fan_width=3.0):
        self.g, self.rho_l, self.rho_v = g, rho_l, rho_v
        self.nh = np.asarray(n, float) / np.linalg.norm(n)
        self.t1, self.t2 = tangents(self.nh)
        self.nu = self.nh
        self.E, self.W = E3, W3
        self.stencil = [(e, w) for e, w in zip(E3, W3) if w < 1 / 3]
        self.d = 3
        self.L, self.h = L, h
        self.n = int(round(L / h))
        self.lam, self.q = lam, q
        self.kk = 2 * np.pi * np.fft.fftfreq(self.n, d=h)
        self.cs = self.E @ self.nh
        ph = np.outer(self.cs, self.kk) / 2
        self.c, self.s = np.cos(ph), np.sin(ph)
        self.den = self.c**2 + 4 * lam * self.s**2
        self.st_shift = [np.exp(1j * self.kk * (e @ self.nh)) for e, _ in self.stencil]
        self.z = np.arange(self.n) * h

        def bump(c, w=fan_width):
            d = (self.z - c + L / 2) % L - L / 2
            gg = np.exp(-0.5 * (d / w) ** 2)
            return gg / gg.sum()
        self.bump = bump
        self.phi = bump(L / 2) - bump(0.0)
        self.psi1 = np.zeros(self.n)
        self.amp = np.zeros(5)  # A, B1, B2, C1, C2
        self.Jn, self.Ut, self.pin = 0.0, np.zeros(2), None
        self.mode = "static"

    def force(self, r):
        p = psi(r)
        P = np.fft.fft(p)
        acc = np.zeros((3, self.n))
        for (e, w), m in zip(self.stencil, self.st_shift):
            acc += w * e[:, None] * np.fft.ifft(P * m).real[None, :]
        F = -self.g * p * acc
        A, B1, B2, C1, C2 = self.amp
        F = F + self.phi[None, :] * (A * self.nh + B1 * self.t1 + B2 * self.t2)[:, None]
        F = F + self.psi1[None, :] * (C1 * self.t1 + C2 * self.t2)[:, None]
        return F

    def initial(self, width=2.853):
        x = self.z - self.L / 2
        d = np.abs(x) - self.L / 4
        return 0.5 * (self.rho_l + self.rho_v) - 0.5 * (self.rho_l - self.rho_v) * np.tanh(2 * d / width)

    def right_interface(self, r):
        mid = 0.5 * (r.max() + r.min())
        i = np.where((r[:-1] > mid) & (r[1:] <= mid))[0]
        return int(i[0])

    def wts(self, z1, d0, d1, which):
        dz = ((self.z - z1) + self.L / 2) % self.L - self.L / 2
        sel = (dz > d0) & (dz < d1)
        X = np.c_[np.ones(sel.sum()), dz[sel]]
        w = np.zeros(self.n)
        w[sel] = np.linalg.pinv(X)[which]
        return w

    def set_interface(self, z1):
        d = (self.z - z1 + self.L / 2) % self.L - self.L / 2
        g1 = np.exp(-0.5 * d**2); g1 /= g1.sum()
        self.psi1 = g1 - self.bump(0.0)
        self.z1 = z1
        self.ws_v = self.wts(z1, 10.0, 18.0, 1)
        self.ws_l = self.wts(z1, -18.0, -10.0, 1)
        dz = ((self.z - z1) + self.L / 2) % self.L - self.L / 2
        sel = (dz > -16) & (dz < -10)
        self.wl = sel / sel.sum()

    def residual_all(self, x, mass):
        n = self.n
        y, amp = x[:4 * n], x[4 * n:]
        self.amp = np.zeros(5)
        if self.mode == "static":
            self.amp[:] = 0.0
        else:
            self.amp[:] = amp
        res = Flat.residual(self, y, mass)
        r, J = y[:n], y[n:].reshape(3, n)
        if self.mode == "static":
            return res
        # mean momentum: normal = Jn; tangential means are free (liquid velocity imposed instead)
        res[n:2 * n] -= self.Jn * self.nh[0]
        res[2 * n:3 * n] -= self.Jn * self.nh[1]
        res[3 * n:4 * n] -= self.Jn * self.nh[2]
        # Flat.residual pins mean(J) = 0 in all components; replace the tangential part of that pinning by the
        # liquid-velocity condition: add back the tangential mean and require u_t(liquid plateau) = Ut
        mJ = J.mean(1)
        tang = mJ - (mJ @ self.nh) * self.nh
        res[n:] -= np.repeat(tang, n)
        ut = (self.q * J / r)
        ul = np.array([self.wl @ (self.t1 @ ut), self.wl @ (self.t2 @ ut)])
        k, val = self.pin
        extra = [y[k] - val,
                 self.ws_v @ (self.t1 @ J), self.ws_v @ (self.t2 @ J),
                 self.ws_l @ (self.t1 @ J), self.ws_l @ (self.t2 @ J)]
        # the tangential mean of J is fixed by the two liquid-velocity rows, folded into the momentum rows above
        # via an extra pair of equations appended here
        extra += list(ul - self.Ut)
        # 4n rows + 7 extra vs 4n + 5 unknowns: the two tangential mean-momentum rows were dropped above, so the
        # system is square when two of the n momentum rows are combined -- use least squares in solve()
        return np.concatenate([res, extra])

    def solve_static(self):
        self.mode = "static"
        r0 = self.initial()
        mass = r0.sum()
        sol = fast_root(lambda x: self.residual_all(np.concatenate([x, np.zeros(5)]), mass), np.concatenate([r0, np.zeros(3 * self.n)]), singular=4)
        x = sol.x
        err = np.abs(self.residual_all(np.concatenate([x, np.zeros(5)]), mass)).max()
        return x[:self.n], x[self.n:].reshape(3, self.n), err, mass

    def solve_flow(self, r0, J0, mass, Jn, Ut, amp0=None):
        self.mode = "flow"
        self.Jn, self.Ut = Jn, np.asarray(Ut, float)
        x0 = np.concatenate([r0, J0.ravel(), np.zeros(5) if amp0 is None else amp0])
        sol = fast_root(lambda x: self.residual_all(x, mass), x0, lsq=True)
        x = sol.x
        err = np.abs(self.residual_all(x, mass)).max()
        return x[:self.n], x[self.n:4 * self.n].reshape(3, self.n), x[4 * self.n:], err


def populations3(fs, r, J, taup=1.0):
    q = fs.q
    wp, wm = 1 / taup, 1 / (q + 0.5)
    j = q * J
    u = j / r
    F = fs.force(r)
    nq = len(fs.W)
    f = np.zeros((nq, fs.n))
    for i in range(nq):
        e, w = fs.E[i], fs.W[i]
        eu, eF = e @ u, e @ F
        Ei = w * r * (4.5 * eu**2 - 1.5 * (u**2).sum(0))
        Sp = w * (9 * eu * eF - 3 * (u * F).sum(0))
        rhs1 = wp * (w * r + Ei) + (1 - wp / 2) * Sp
        rhs2 = 3 * w * (wm * (e @ j) + (1 - wm / 2) * eF)
        x = fs.kk * fs.cs[i]
        c, s = np.cos(x), 1j * np.sin(x)
        a11, a12, a21, a22 = c - 1 + wp, s, s, c - 1 + wm
        det = a11 * a22 - a12 * a21
        det = np.where(np.abs(det) < 1e-300, 1e-300, det)
        R1, R2 = np.fft.fft(rhs1), np.fft.fft(rhs2)
        p = np.fft.ifft((a22 * R1 - a12 * R2) / det).real
        m = np.fft.ifft((a11 * R2 - a21 * R1) / det).real
        f[i] = p + m
    fstar = np.array([np.fft.ifft(np.fft.fft(f[i]) * np.exp(1j * fs.kk * fs.cs[i])).real for i in range(nq)])
    chk = dict(mass=float(np.abs(f.sum(0) - r).max()), mom=float(np.abs(np.einsum("ia,in->an", fs.E, f) + F / 2 - j).max()))
    return f, fstar, chk


def box(fs, c):
    k = fs.kk
    with np.errstate(invalid="ignore", divide="ignore"):
        B = (np.exp(1j * k * c) - 1) / (1j * k * c)
    B[np.abs(k * c) < 1e-12] = 1.0
    return B


def stress3(fs, r, J):
    f, fstar, chk = populations3(fs, r, J)
    nh, t1, t2 = fs.nh, fs.t1, fs.t2
    Pnn = np.zeros(fs.n, complex); Ptt = np.zeros(fs.n, complex)
    for i in range(1, len(fs.W)):
        e = fs.E[i]
        V = np.fft.fft(fstar[i])
        Bx = box(fs, fs.cs[i]) if abs(fs.cs[i]) > 1e-12 else 1.0
        Pnn += (e @ nh) ** 2 * V * Bx
        Ptt += 0.5 * ((e @ t1) ** 2 + (e @ t2) ** 2) * V * Bx
    ps = psi(r); P = np.fft.fft(ps)
    for (e, w), mshift in zip(fs.stencil, fs.st_shift):
        c = e @ nh
        V = np.fft.fft(0.5 * fs.g * w * ps * np.fft.ifft(P * mshift).real)
        Bx = box(fs, c) if abs(c) > 1e-12 else 1.0
        Pnn += (e @ nh) ** 2 * V * Bx
        Ptt += 0.5 * ((e @ t1) ** 2 + (e @ t2) ** 2) * V * Bx
    return np.fft.ifft(Pnn).real, np.fft.ifft(Ptt).real, chk


def tension_along(fs, r, J, t, margin=8.0):
    """Component t.gamma.t of the surface stress: excess of P_nn - P_tt for one tangential direction t."""
    f, fstar, _ = populations3(fs, r, J)
    nh = fs.nh
    g = np.zeros(fs.n, complex)
    for i in range(1, len(fs.W)):
        e = fs.E[i]
        Bx = box(fs, fs.cs[i]) if abs(fs.cs[i]) > 1e-12 else 1.0
        g += ((e @ nh) ** 2 - (e @ t) ** 2) * np.fft.fft(fstar[i]) * Bx
    ps = psi(r); P = np.fft.fft(ps)
    for (e, w), mshift in zip(fs.stencil, fs.st_shift):
        c = e @ nh
        Bx = box(fs, c) if abs(c) > 1e-12 else 1.0
        g += ((e @ nh) ** 2 - (e @ t) ** 2) * np.fft.fft(0.5 * fs.g * w * ps * np.fft.ifft(P * mshift).real) * Bx
    g = np.fft.ifft(g).real
    return lm.excess_moment(fs.z, g, r, fs.h, fs.L / 2 + margin, fs.L - margin, 1 / fs.h, fs.n, r, t @ (fs.q * J / r))[0]


def surface_stress(fs, r, J):
    """Mean tension and traceless in-plane part (3x3 Cartesian tensor) of the surface stress gamma = T P + D."""
    t1, t2 = fs.t1, fs.t2
    g1, g2, g12 = (tension_along(fs, r, J, t) for t in (t1, t2, (t1 + t2) / np.sqrt(2)))
    T = 0.5 * (g1 + g2)
    d11, d12 = 0.5 * (g1 - g2), g12 - T
    return T, d11 * (np.outer(t1, t1) - np.outer(t2, t2)) + d12 * (np.outer(t1, t2) + np.outer(t2, t1))


def tension3(fs, r, J, margin=8.0):
    Pnn, Ptt, chk = stress3(fs, r, J)
    g = Pnn - Ptt
    z0, z1 = fs.L / 2 + margin, fs.L - margin
    u = fs.q * J / r
    # convective bulk term: rho |u_t|^2 averaged over the two tangential directions
    ut = np.sqrt(0.5 * ((fs.t1 @ u) ** 2 + (fs.t2 @ u) ** 2))
    sig, M, ze = lm.excess_moment(fs.z, g, r, fs.h, z0, z1, 1 / fs.h, fs.n, r, ut)
    win = (fs.z > z0 + 2) & (fs.z < z1 - 2)
    chk["pnn_var"] = float(np.ptp(Pnn[win]))
    return sig, M, chk
