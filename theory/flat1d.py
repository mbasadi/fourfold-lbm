"""Steady flat interfaces from the exact closed-form equations (manuscript Prop. 1), for any
rational normal (a, b) and any Lambda, without time stepping.

Fields depend on n = a x + b y (mod N). Unknowns rho_n and the reduced momentum J_n = j_n/q
(two components). Equations: momentum (2N) and mass (N); their k = 0 parts vanish identically
and are replaced by fixed mass and zero mean momentum. The quadratic equilibrium term E_i is
included when q = tau- - 1/2 is given, and dropped (Lambda-only limit) when q is None.
"""

import numpy as np
from scipy.optimize import root

E = np.array(
    [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
E3 = np.array(
    [(0, 0, 0)]
    + [
        (sx * (a == 0), sx * (a == 1), sx * (a == 2))
        for a in range(3)
        for sx in (1, -1)
    ]
    + [
        tuple(v)
        for v in (
            (1, 1, 0),
            (-1, -1, 0),
            (1, -1, 0),
            (-1, 1, 0),
            (1, 0, 1),
            (-1, 0, -1),
            (1, 0, -1),
            (-1, 0, 1),
            (0, 1, 1),
            (0, -1, -1),
            (0, 1, -1),
            (0, -1, 1),
        )
    ]
)
W3 = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
G = -5.5
RHO_L, RHO_V = 2.2469301651685667, 0.055759661281720184


def psi(r):
    return 1 - np.exp(-r)


def tuned(e4):
    s = -e4 / 2
    return 8 / 15 + 4 * s / 3, 1 / 15 - s / 6, -1 / 30 - 5 * s / 24, 0, -1 / 240 - s / 48


def mixed(al):
    return (1 - al) / 3 + al * 4 / 15, (1 - al) / 12 + al / 10, al / 120, 0, 0


def force_stencil(name):
    """Force stencils of solver/sc2d.c: "0" (D2Q9 weights), "6" and "8" (higher-order isotropy); "6p", "8p": stencils of Lulli et al.,
    PRE 103, 063309 (2021), Table II, with the axis-normal interface of "6" and "8" and a fourth-order isotropic pressure tensor;
    "e<e4>": stencils of Lulli and Ching, PRE 112, 035308 (2025), Table II, isotropic to sixth order, whose fourth moment e4 sets the interface width;
    "m<alpha>": (1 - alpha) "0" + alpha "6", sixth-moment anisotropy 1 - alpha times that of "0"."""
    w1, w2, w4, w5, w8 = {
        "0": (1 / 3, 1 / 12, 0, 0, 0),
        "6": (4 / 15, 1 / 10, 1 / 120, 0, 0),
        "8": (4 / 21, 4 / 45, 1 / 60, 2 / 315, 1 / 5040),
        "6p": (19 / 60, 1 / 15, -1 / 240, 1 / 120, -1 / 480),
        "8p": (4 / 15, 4 / 105, -1 / 420, 2 / 105, -1 / 336),
    }[name] if name[0] not in "em" else tuned(float(name[1:])) if name[0] == "e" else mixed(float(name[1:]))
    table = {1: w1, 2: w2, 4: w4, 5: w5, 8: w8}
    out = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            w = table.get(dx * dx + dy * dy, 0)
            if w != 0:
                out.append((np.array([dx, dy]), w / 3))
    return out


class Flat:
    second = 1.0  # 1: Guo source; 0: the same source without its second-order moment (Buick and Greated)

    def __init__(
        self, normal, n, lam, q=None, g=G, rho_l=RHO_L, rho_v=RHO_V, stencil="0"
    ):
        self.g, self.rho_l, self.rho_v = g, rho_l, rho_v
        self.nu = np.array(normal)
        if len(normal) == 3:  # D3Q19 lattice, D3Q19 force stencil
            self.E, self.W = E3, W3
            self.stencil = [(e, w) for e, w in zip(E3, W3) if w < 1 / 3]
        else:
            self.E, self.W = E, W
            self.stencil = force_stencil(stencil)
        self.d = len(normal)
        self.n, self.lam, self.q = n, lam, q
        self.sig = self.E @ self.nu
        k = 2 * np.pi * np.fft.fftfreq(n)
        th = np.outer(self.sig, k) / 2
        self.c, self.s = np.cos(th), np.sin(th)
        self.den = self.c**2 + 4 * lam * self.s**2

    def force(self, r):
        p = psi(r)
        acc = np.zeros((self.d, self.n))
        for e, w in self.stencil:
            acc += w * e[:, None] * np.roll(p, -int(e @ self.nu))[None, :]
        return -self.g * p * acc

    def residual(self, x, mass):
        n, lam = self.n, self.lam
        r, J = x[:n], x[n:].reshape(self.d, n)
        F = self.force(r)
        mom = np.zeros((self.d, n), complex)
        mas = np.zeros(n, complex)
        for i in range(len(self.W)):
            e = self.E[i]
            eJ, eF = e @ J, e @ F
            extra = self.second * (9 * eJ * eF - 3 * (J * F).sum(0)) / r * lam  # Lambda * S_i / w_i
            if self.q is not None:
                u = self.q * J / r
                extra = extra + r * (
                    4.5 * (e @ u) ** 2 - 1.5 * (u**2).sum(0)
                )  # E_i / w_i
            a = np.fft.fft(3 * (eF + eJ))
            b = np.fft.fft(r + extra)
            c, s = self.c[i], self.s[i]
            ri = (c**2 * a - 2j * s * c * b) / self.den[i]
            tri = 1j * s * (c * a - 2j * s * b) / self.den[i]
            mom += self.W[i] * e[:, None] * ri[None, :]
            mas += self.W[i] * tri
        mom -= np.fft.fft(J, axis=1)
        out = np.concatenate(
            [
                np.fft.ifft(mas).real + (r.sum() - mass) / n,
                (np.fft.ifft(mom, axis=1).real + J.sum(1)[:, None] / n).ravel(),
            ]
        )
        return out

    def initial(self, shift=0.0, frac=0.5):
        x = np.arange(self.n) - self.n / 2 + shift
        d = np.abs(x) - frac * self.n / 2
        w0 = 2.853 * np.sqrt((self.nu**2).sum())  # width in units of n
        return 0.5 * (self.rho_l + self.rho_v) - 0.5 * (
            self.rho_l - self.rho_v
        ) * np.tanh(2 * d / w0)

    def solve(self, r0=None, J0=None, mass=None):
        r0 = self.initial() if r0 is None else r0
        J0 = np.zeros((self.d, self.n)) if J0 is None else J0
        mass = r0.sum() if mass is None else mass
        sol = root(
            self.residual,
            np.concatenate([r0, J0.ravel()]),
            args=(mass,),
            method="hybr",
            options={"xtol": 1e-13, "maxfev": 200000},
        )
        x = sol.x
        res = np.abs(self.residual(x, mass)).max()
        return x[: self.n], x[self.n :].reshape(self.d, self.n), res


def plateaus(r):
    return r.min(), r.max()


if __name__ == "__main__":
    for normal, lam, q in (
        ((1, 0), 0.25, None),
        ((1, 1), 0.25, None),
        ((1, 1), 0.25, 1.5),
        ((1, 1), 0.1, None),
        ((1, 1), 0.1, 0.0667),
    ):
        fl = Flat(normal, 64, lam, q)
        r, J, res = fl.solve()
        rv, rl = plateaus(r)
        qq = q if q is not None else 1.0
        un = qq * J / r
        print(
            f"normal={normal} Lambda={lam} q={q}: resid {res:.1e} rho_v={rv:.6f} rho_l={rl:.6f} max|J|={np.abs(J).max():.3e} max|u| (q={qq})={np.abs(un).max():.3e}"
        )
