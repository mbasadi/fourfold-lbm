"""EXPLORATORY, NOT USED FOR RESULTS. With these boundary conditions the reservoir buffer acts as a
mass and momentum source, and the outflow selects the same through-flux state whatever flux or
reservoir density is prescribed, so the kinetic relation m(rho_L) is not obtained. Kept as the
starting point for a proper open-boundary inner solver (see notes/plan.md, mechanism part 2).

Inner problem with through-flux: a single flat interface of rational normal (a, b) on an open
1D-reduced D2Q9 lattice (same TRT + Guo + Shan-Chen scheme as solver/sc2d.c, fields depending only on
k = a x + b y). Liquid end (k < 0): incoming populations from the equilibrium at the prescribed density rho_L, with
the normal velocity of the first interior node and zero tangential velocity (the liquid frame).
Vapor end (k >= M): zero-gradient outflow. The flux m and the vapor state are not imposed: they are
selected by the interface (kinetic relation m(rho_L; orientation)). Time-stepped to steady state.

Returns plateau densities, the mass flux m (= rho u_n, uniform), the vapor tangential velocity
(slip relative to the liquid, which enters with u_t = 0) and the steady profiles.
"""

import numpy as np

E = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
G = -5.5
RHO_L, RHO_V = 2.2469301651685667, 0.055759661281720184


def stencil(name="0"):
    w1, w2, w4, w5, w8 = {
        "0": (1 / 3, 1 / 12, 0, 0, 0),
        "6": (4 / 15, 1 / 10, 1 / 120, 0, 0),
        "8": (4 / 21, 4 / 45, 1 / 60, 2 / 315, 1 / 5040),
    }[name]
    table = {1: w1, 2: w2, 4: w4, 5: w5, 8: w8}
    return [
        (np.array([dx, dy]), table[dx * dx + dy * dy] / 3)
        for dy in range(-2, 3)
        for dx in range(-2, 3)
        if table.get(dx * dx + dy * dy, 0) > 0
    ]


def feq(r, u):
    eu = u @ E.T  # (n, 9)
    uu = (u**2).sum(1)[:, None]
    return W * r[:, None] * (1 + 3 * eu + 4.5 * eu**2 - 1.5 * uu)


class Strip:
    def __init__(self, normal, M, lam, taup=1.0, g=G, sten="0"):
        self.nu = np.array(normal)
        self.nh = self.nu / np.linalg.norm(self.nu)
        self.th = np.array([-self.nh[1], self.nh[0]])
        self.s = E @ self.nu
        self.st = [(e, w, int(e @ self.nu)) for e, w in stencil(sten)]
        self.gh = int(max(np.abs(self.s).max(), max(abs(k) for _, _, k in self.st)))
        self.M, self.g = M, g
        self.mode = "flux"
        self.tp = taup
        self.tm = 0.5 + lam / (taup - 0.5)

    def force(self, rho_ext):
        gh, M = self.gh, self.M
        p = 1 - np.exp(-rho_ext)
        acc = np.zeros((M, 2))
        for e, w, k in self.st:
            acc += w * e[None, :] * p[gh + k : gh + k + M, None]
        return -self.g * p[gh : gh + M, None] * acc

    def run(self, rho_L, m=0.0, steps=40000, frac=0.45, f0=None, w0=2.853, tol=1e-12):
        M, gh = self.M, self.gh
        dist = (np.arange(M) - frac * M) / np.linalg.norm(self.nu)
        r0 = 0.5 * (rho_L + RHO_V) - 0.5 * (rho_L - RHO_V) * np.tanh(2 * dist / w0)
        uL = np.array([m / rho_L * self.nh])
        f = feq(r0, np.zeros((M, 2))) if f0 is None else f0.copy()
        fin_L = feq(np.full(gh, rho_L), np.repeat(uL, gh, 0))
        ip, im = 1 / self.tp, 1 / self.tm
        last = None
        mass0, integ, kp, ki = f.sum(), 0.0, 2e-3, 2e-6
        if self.mode != "flux":
            integ = m / ki
        for t in range(steps):
            rho = f.sum(1)
            rho_ext = np.concatenate([np.full(gh, rho_L), rho, np.full(gh, rho[-1])])
            F = self.force(rho_ext)
            u = (f @ E + 0.5 * F) / rho[:, None]
            fe = feq(rho, u)
            eu, eF = u @ E.T, F @ E.T
            uF = (u * F).sum(1)[:, None]
            S = W * (3 * (eF - uF) + 9 * eu * eF)
            fp, fm = 0.5 * (f + f[:, OPP]), 0.5 * (f - f[:, OPP])
            ep, em = 0.5 * (fe + fe[:, OPP]), 0.5 * (fe - fe[:, OPP])
            Sp, Sm = 0.5 * (S + S[:, OPP]), 0.5 * (S - S[:, OPP])
            post = f - (fp - ep) * ip - (fm - em) * im + (1 - 0.5 * ip) * Sp + (1 - 0.5 * im) * Sm
            # liquid reservoir: ghosts and a buffer of gh nodes at equilibrium with rho_L, normal velocity
            # m_in/rho_L and zero tangential velocity. m_in is steered (PI control on the mass in the
            # domain) so that the interface stays where it is: at convergence m_in is the flux the
            # interface selects.
            mass = rho.sum()
            err = (mass0 - mass) / np.linalg.norm(self.nu)
            integ += err
            if self.mode == "flux":  # flux prescribed, reservoir density steered
                m_in = m
                rho_b = rho_L + kp * err + ki * integ
            else:  # reservoir density prescribed, flux steered
                m_in = kp * err + ki * integ
                rho_b = rho_L
            fin_L = feq(np.full(gh, rho_b), np.repeat([m_in / rho_b * self.nh], gh, 0))
            post[:gh] = fin_L
            ext = np.concatenate([fin_L, post, np.repeat(post[-1:], gh, 0)])
            fn = np.empty_like(f)
            for i in range(9):
                fn[:, i] = ext[gh - self.s[i] : gh - self.s[i] + M, i]
            if t % 2000 == 0:
                if last is not None and np.abs(fn - last).max() < tol and abs(err) < 1e-8:
                    f = fn
                    break
                last = fn.copy()
            f = fn
        rho = f.sum(1)
        rho_ext = np.concatenate([np.full(gh, rho_L), rho, np.full(gh, rho[-1])])
        F = self.force(rho_ext)
        u = (f @ E + 0.5 * F) / rho[:, None]
        j = rho[:, None] * u
        return dict(
            rho=rho, u=u, f=f, t=t,
            rho_v=rho[-5:].mean(), rho_l=rho[2 * self.gh : 2 * self.gh + 5].mean(),
            m_in=m_in, mass_err=err, rho_b=rho_b,
            m=(j @ self.nh)[-5:].mean(), m_l=(j @ self.nh)[2 * self.gh : 2 * self.gh + 5].mean(),
            ut_v=(u @ self.th)[-5:].mean(), ut_l=(u @ self.th)[2 * self.gh : 2 * self.gh + 5].mean(),
            Jt=(j @ self.th), Jn=(j @ self.nh),
        )


if __name__ == "__main__":
    import sys

    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
    for normal, M in (((1, 0), 60), ((1, 1), 90), ((2, 1), 130)):
        s = Strip(normal, M, lam)
        for rl in (RHO_L,):
            o = s.run(rl, steps=int(sys.argv[2]) if len(sys.argv) > 2 else 40000)
            print(
                f"{normal} Lambda={lam}: steps={o['t']} rho_l={o['rho_l']:.6f} rho_v={o['rho_v']:.6f} "
                f"m_v={o['m']:+.3e} m_l={o['m_l']:+.3e} ut_v={o['ut_v']:+.3e} ut_l={o['ut_l']:+.1e}"
            )
