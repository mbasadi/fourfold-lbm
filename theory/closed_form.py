"""Leading order in the gradients of the anisotropy expansion (theory/round_drop.py), lattice-weight force stencil (nu m in units of the viscosity).

At this order the round drop and its fourfold response are ordinary differential equations (class Response), and the coefficients of
a4 = B + A1/R + A2/R^2 + ... follow from the flat profile. explicit() gives B and A1 as integrals over the profile, with one source function
    Xi = (Lambda - 1/10)/144 rho'''' - G/1440 (psi psi'''' - psi' psi''' + psi''^2/2),
the fourfold part of the normal stress; the hoop and shear parts are -Xi/3 and -2 Xi/3. A2 is taken from the differential equations.
Force part F and collision part C (per unit of Lambda - 1/10) are kept separate.

closed_form.py              table of B, A1, A2 -> data/closure/closed_form.json
closed_form.py practical    four numbers per interaction strength from the full theory (round_drop.json), against the drops"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as ss
import sympy as sp
from scipy.sparse.linalg import splu
from scipy.special import ive, kve

from zero_formula import coexistence, formula

ROOT = Path(__file__).resolve().parents[1]
s, q, P, r, G = sp.symbols("s q P r G")  # psi, psi', normal pressure, radius
_rho = -sp.log(1 - s)
_s2 = 12 / (G * s) * (P - _rho / 3 - G * s**2 / 6) - q / r


def _D(u):
    return sp.diff(u, s) * q + sp.diff(u, q) * _s2 + sp.diff(u, P) * G / 18 * q**2 / r + sp.diff(u, r)


def _H(n, u):
    """n-fold harmonic on a radial function: r^n (d/dr / r)^n"""
    for _ in range(n):
        u = _D(u) / r
    return r**n * u


def _M5(u):
    """fourfold parts (radial cos 4theta, tangential sin 4theta) of sum_i w_i e_i (e_i.grad)^5 u"""
    h4, h3 = _H(4, u), _H(3, _D(_D(u)) + _D(u) / r)
    return -(2 * _D(h4) + 4 * h3) / 72, (8 * h4 / r + 4 * h3) / 72


_v = (s, q, P, r, G)
_force = {k: [sp.lambdify(_v, c * u, "numpy", cse=True) for u in _M5(f)] for k, c, f in (("F", -G / 120 * s, s), ("C", sp.Rational(1, 12), _rho))}


def _normal(kind):
    """fourfold part of the normal stress of the source on a radial field: sum_i w_i e_r^2 X(e_i), X = D^4 rho or psi D^4 psi - D psi D^3 psi + (D^2 psi)^2/2"""
    c = sp.symbols("c")

    def along(u, n):
        cur = {0: u}
        for _ in range(n):
            new = {}
            for k, g in cur.items():
                new[k + 1] = new.get(k + 1, 0) + _D(g) - k * g / r
                if k:
                    new[k - 1] = new.get(k - 1, 0) + k * g / r
            cur = new
        return sum(g * c**k for k, g in cur.items())

    X = -along(_rho, 4) / 12 if kind == "C" else G / 120 * (s * along(s, 4) - along(s, 1) * along(s, 3) + along(s, 2) ** 2 / 2)
    al = sp.symbols("al")
    out = 0
    for (k,), g in sp.Poly(sp.expand(X), c).terms():
        out += g * sp.integrate(sp.expand((sp.cos(al) ** (k + 2) * sp.cos(4 * al)).rewrite(sp.cos)), (al, 0, 2 * sp.pi)) / sp.pi * (sp.Rational(4, 9) - sp.Rational(32, 36))
    return sp.lambdify(_v, out, "numpy", cse=True)


_Xi = {k: _normal(k) for k in "FC"}


def dp(x, g):
    return 1 / (3 * (1 - x)) + g * x / 3


class Round:
    """radial drop: P = p(psi) + (G/12) psi (psi'' + psi'/r), P' = (G/18) psi'^2/r, on a uniform grid across the interface"""

    def __init__(self, g, R, n=1400):
        self.G, (P0, self.sv, self.sl), f = g, coexistence(g, 0.0), formula(g)
        self.W, L = f["width"], 9 * f["width"]
        self.z = z = np.linspace(-min(L, 0.93 * R), L, n)
        self.h = h = z[1] - z[0]
        self.r = x = R + z
        c1 = np.array([1 / 280, -4 / 105, 1 / 5, -4 / 5, 0, 4 / 5, -1 / 5, 4 / 105, -1 / 280]) / h
        c2 = np.array([-1 / 560, 8 / 315, -1 / 5, 8 / 5, -205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560]) / h**2
        self.D1, self.D2 = self._mat(c1, -4, n), self._mat(c2, -4, n)
        self.Q = self._mat(np.array([11, -93, 802, 802, -93, 11]) / 1440 * h, -2, n)[:-1]  # integral over one cell
        self.E = ss.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)).tocsr()
        i0, mid = np.argmin(abs(z)), 0.5 * (self.sl + self.sv)
        y, p = mid - 0.5 * (self.sl - self.sv) * np.tanh(2 * z / self.W), np.full(n, P0)
        for _ in range(60):
            d = self.D1 @ y
            lap = self.D2 @ y + d / x
            res = np.concatenate([g / 12 * y * lap - np.log1p(-y) / 3 + g * y * y / 6 - p, self.E @ p - self.Q @ (g / 18 * d * d / x), [y[i0] - mid]])
            J = ss.bmat([[ss.diags(g / 12 * lap + dp(y, g)) + ss.diags(g / 12 * y) @ (self.D2 + ss.diags(1 / x) @ self.D1), -ss.identity(n)],
                         [ss.vstack([-self.Q @ ss.diags(g / 9 * d / x) @ self.D1, ss.csr_matrix(([1.0], ([0], [i0])), shape=(1, n))]), ss.vstack([self.E, ss.csr_matrix((1, n))])]], format="csc")
            dx = splu(J).solve(-res)
            y, p = y + dx[:n] * min(1, 0.2 / abs(dx[:n]).max()), p + dx[n:]
            if abs(dx[:n]).max() < 1e-13:
                break
        self.s, self.P, self.q, self.rho = y, p, self.D1 @ y, -np.log1p(-y)
        a, b, rl, rv = x[0], x[-1], self.rho[0], self.rho[-1]
        M = (self.rho * x).sum() * h - 0.5 * h * (rl * a + rv * b)
        self.Re = np.sqrt((2 * M - rv * b * b + rl * a * a) / (rl - rv))

    @staticmethod
    def _mat(c, first, n):
        i = np.arange(n)
        return ss.csr_matrix((np.repeat(c, n), (np.tile(i, len(c)), np.concatenate([np.clip(i + first + k, 0, n - 1) for k in range(len(c))]))), shape=(n, n))

    def cum(self, f):
        return np.concatenate([[0], np.cumsum(self.Q @ f)])

    def integral(self, f):
        return (self.Q @ f).sum()

    def args(self):
        return self.s, self.q, self.P, self.r, self.G


class Response(Round):
    """fourfold response: y = (psi4, psi4', M = rho U, V, N, X), y' = A y + b, joined to the Stokes flows of the two phases"""

    def solve(self, kind):
        g, n, h, x, y0, d, rh = self.G, len(self.z), self.h, self.r, self.s, self.q, self.rho
        fr, ft = (f(*self.args()) for f in _force[kind])
        ln, lap, dpp, c = d / (1 - y0) / rh, 12 / (g * y0) * (self.P - rh / 3 - g * y0**2 / 6), dp(y0, g), 12 / (g * y0)
        a = {(0, 1): np.ones(n), (1, 4): -c, (1, 2): c * (-2 / x - 2 * ln), (1, 3): -8 * c * rh / x, (1, 0): -c * dpp - lap / y0 + 16 / x**2, (1, 1): -1 / x,
             (2, 2): -1 / x, (2, 3): -4 * rh / x, (3, 5): 1 / rh, (3, 3): 1 / x, (3, 2): 4 / (rh * x), (3, 0): 2 * g / 9 * d / (x * rh),
             (4, 2): (4 / x + 2 * ln) / x, (4, 3): 16 * rh / x**2, (4, 1): -g / 9 * d / x, (4, 5): -4 / x,
             (5, 5): -2 / x, (5, 4): 4 / x, (5, 2): (16 / x + 8 * ln) / x, (5, 3): 64 * rh / x**2, (5, 1): -4 * g / 9 * d / x}
        A = ss.bmat([[(self.E if i == j else 0) - (self.Q @ ss.diags(a[i, j]) if (i, j) in a else 0) if i == j or (i, j) in a else None for j in range(6)] for i in range(6)])
        R, z4 = self.Re, np.zeros(4 * (n - 1))
        B = []
        for e, side in ((0, 1), (-1, -1)):
            t, rl, k = x[e] / R, rh[e], np.sqrt(-12 * dpp[e] / (g * y0[e]))
            K = k * x[e]
            if side > 0:
                m = [[0, 0, 4 * t**3 * rl, -4 * t**3, 24 * rl * t**2 / R, -24 * rl * t**2 / R], [20 * rl * t**4 / dpp[e] / R, 80 * rl * t**3 / dpp[e] / R**2, 4 * rl * t**5, -6 * t**5, 20 * rl * t**4 / R, -40 * rl * t**4 / R],
                     [1, k * (ive(3, K) / ive(4, K) - 4 / K), 0, 0, 0, 0]]
            else:
                m = [[0, 0, 4 * rl * t**-5.0, 4 * t**-5.0, -40 * rl * t**-6.0 / R, -40 * rl * t**-6.0 / R], [12 * rl * t**-4.0 / dpp[e] / R, -48 * rl * t**-5.0 / dpp[e] / R**2, 4 * rl * t**-3.0, 2 * t**-3.0, -36 * rl * t**-4.0 / R, -24 * rl * t**-4.0 / R],
                     [1, k * (-kve(3, K) / kve(4, K) - 4 / K), 0, 0, 0, 0]]
            B.append(np.array(m).T)
        rows = []
        for e, b in zip((0, n - 1), B):
            Z = np.linalg.svd(b / np.linalg.norm(b, axis=0))[0][:, 3:].T
            rows.append(ss.csr_matrix((Z.ravel(), (np.repeat(np.arange(3), 6), np.tile(np.arange(6) * n + e, 3))), shape=(3, 6 * n)))
        y = splu(ss.vstack([A] + rows).tocsc()).solve(np.concatenate([z4, -(self.Q @ fr), -(self.Q @ ft), np.zeros(6)])).reshape(6, n)
        cl, cr = (np.linalg.lstsq(b, y[:, e], rcond=None)[0] for b, e in zip(B, (0, -1)))
        r4 = y[0] / (1 - y0)
        bl, bv = 20 * rh[0] * cl[1] / dpp[0] / R / (1 - y0[0]), 12 * rh[-1] * cr[1] / dpp[-1] / R / (1 - y0[-1])
        ex = (r4 * x).sum() * h - 0.5 * h * (r4[0] * x[0] + r4[-1] * x[-1]) - bl * (R**6 - x[0] ** 6) / 6 / R**4 + bv * R**4 * (x[-1] ** -2.0 - R**-2.0) / 2
        return dict(R=R, a4=ex / ((rh[0] - rh[-1]) * R**2), m_l=4 * rh[0] * (cl[0] + cl[1]), m_v=4 * rh[-1] * (cr[0] + cr[1]), t_l=-4 * cl[0] - 6 * cl[1], t_v=4 * cr[0] + 2 * cr[1])


def explicit(g, kind, radii=(300.0, 600.0, 1200.0, 2400.0)):
    """B and A1 from integrals over the flat profile (E1 and sigma1: first order of the round profile)"""
    d = Round(g, 1e6)
    z, h, cum, I = d.z + d.r[0] - d.z[0] - d.Re, d.h, d.cum, d.integral
    y, dy, rh, rl, rv = d.s, d.q, d.rho, d.rho[0], d.rho[-1]
    w, ln, st = dy / y, dy / (1 - y) / rh, -(g / 18) * dy**2
    sig, Xi, L = I(st), _Xi[kind](*d.args()), I(w * ln)
    m4 = -I(w * Xi) / (2 * L)
    B = -m4 / sig
    # response of the profile: (G/12)(chi'' + chi psi''/psi) + p' chi/psi = -(Xi + 2 m4 (ln rho)')/psi, no change of the equimolar position
    lap = 12 / (g * y) * (d.P - rh / 3 - g * y**2 / 6)
    A = ss.diags(np.full(len(z), g / 12)) @ d.D2 + ss.diags(g / 12 * lap / y + dp(y, g) / y)
    chi = splu(ss.bmat([[A, ss.csr_matrix(dy[:, None])], [ss.csr_matrix((h / (1 - y))[None, :]), None]], format="csc")).solve(np.append(-(Xi + 2 * m4 * ln) / y, 0))[:-1]
    f = 2 * m4 * ln + 4 * Xi / 3 - (g / 9) * dy * (d.D1 @ chi)
    T4, Z = I(f), I(z * f)
    v = -(2 / 3) * cum(Xi / rh)
    tl = -((T4 + m4) / 2 + rv * v[-1]) / (rl + rv)
    V = tl + v
    qe = -I(z * (d.D1 @ (rh * V)))
    M1 = -cum(m4 + 4 * rh * V) - z[0] * (m4 + 4 * rl * tl)
    N1 = 8 * m4 + 2 * rl * tl + cum(f) + 15 * B * cum(st)
    u, e, sr = [], [], []
    for R in radii:
        c = Round(g, R)
        j, wc, lc = c.r / c.Re, c.q / c.s, c.q / (1 - c.s) / c.rho
        u.append(1 / c.Re)
        e.append(c.integral(j * wc * (_Xi[kind](*c.args()) + 2 * m4 * lc)))
        sr.append(c.integral(-(g / 18) * c.q**2 / j))
    E1, s1 = (np.linalg.solve(np.vander(u, len(u), increasing=True), k)[1] for k in (e, sr))
    m1 = (-E1 - I(w * (N1 + 2 * (m4 + 4 * rh * V) + 2 * ln * (2 * qe + M1))) + 22.5 * B * sig + I(chi * st / y)) / (2 * L)
    return dict(B=float(B), A1=float(-(m1 + Z + B * s1) / sig), sigma=float(sig), width=float(d.W), m4=float(m4), T4=float(T4), Z=float(Z))


def table():
    out = []
    for g in (-4.2, -4.4, -4.6, -4.8, -5.0, -5.25, -5.5, -5.8):
        o = dict(G=g)
        D = [Response(g, R) for R in (400.0, 800.0, 1600.0, 3200.0, 6400.0)]
        for k in "FC":
            v = [d.solve(k) for d in D]
            c = np.polyfit([1 / x["R"] for x in v], [x["a4"] for x in v], 4)[::-1]
            o[k] = dict(explicit(g, k), B_ode=float(c[0]), A1_ode=float(c[1]), A2_ode=float(c[2]))
        out.append(o)
        print(f"G {g} W {o['F']['width']:.2f}  " + "  ".join(f"{k}: B {o[k]['B'] * 1e4:+.3f}e-4 (ODE {o[k]['B_ode'] * 1e4:+.3f})  A1 {o[k]['A1']:+.5f} (ODE {o[k]['A1_ode']:+.5f})  A2 {o[k]['A2_ode']:+.3f}" for k in "FC"), flush=True)
    json.dump(out, open(ROOT / "data/closure/closed_form.json", "w"), indent=1)


def practical():
    """a4 = B + (a0 + a1 x)/R + (b0 + b1 x)/R^2, x = Lambda - 1/10: least squares on the full theory at R = 20-140, no drops"""
    cases = [c for c in json.load(open(ROOT / "data/closure/round_drop.json")) if c["kind"] == "large" and c["model"][0] == "G"]
    out, E = [], []
    for g in (-5.0, -5.5, -5.8):
        cs, X, Y = [c for c in cases if c["model"] == f"G{g}"], [], []
        for c in cs:
            x = c["Lambda"] - 0.1
            for o in c["theory"]:
                X.append([1 / o["R"], x / o["R"], 1 / o["R"] ** 2, x / o["R"] ** 2])
                Y.append(o["a4"] - c["limit"]["a4"][0])
        k = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
        for c in cs:
            R, x = np.array(c["R"]), c["Lambda"] - 0.1
            e = c["B"] + (k[0] + k[1] * x) / R + (k[2] + k[3] * x) / R**2 - np.array(c["a4"])
            E += list(e)
        out.append(dict(G=g, a0=k[0], a1=k[1], b0=k[2], b1=k[3]))
        print(f"G {g}: a0 {k[0]:+.4f} a1 {k[1]:+.4f} b0 {k[2]:+.3f} b1 {k[3]:+.3f}")
    E = np.array(E)
    print(f"{len(E)} averages of drops: rms {np.sqrt((E**2).mean()):.2e}, largest {abs(E).max():.2e}")
    return out


if __name__ == "__main__":
    practical() if sys.argv[1:] == ["practical"] else table()
