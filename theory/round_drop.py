"""Fourfold deformation of a drop of any radius: expansion in the lattice anisotropy, not in the curvature.

The exact steady equations (manuscript Prop. 1, slow flow: without the quadratic equilibrium) are sums over links. Averaged over the
orientation of the lattice, each link sum becomes an isotropic operator that still contains all orders in the gradients. The averaged
equations have a radial drop rho0(r), J0(r) for every radius. The rest of each link sum varies as cos 4theta (then 8theta, ...) and is
treated to first order: acting on the radial drop it gives a source, and the response (rho4 cos 4theta, Jr cos 4theta, Jt sin 4theta) solves a
linear radial problem with the averaged operators. The radius enters exactly; there is no expansion in 1/R and no input from drops.

Operators: G(D) = 1/(1 - 4 Lambda T^2) and R(D) = 2 T G(D), T = tanh(D/2), are sums of shifts, sum_j c_j exp(jD), with c_j ~ z0^|j|,
z0 = -(1 - 2 sqrt(Lambda))/(1 + 2 sqrt(Lambda)). A shift by j links from (r, 0) at the angle chi leads to (r', th'), where a radial field is
interpolated (Lagrange, NP points, parity at the center).

round_drop.py MODEL LAMBDA R   one drop (MODEL: a key of MODELS)
round_drop.py scan             all stored drops and the predictions for models without drops -> data/closure/round_drop.json
round_drop.py report           table of the comparison"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sps
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import splu

from flat1d import force_stencil

ROOT = Path(__file__).resolve().parents[1]
NP = 8


def kernels(lam, tol=1e-13):
    """shift coefficients of G and R: arrays over j = -J..J"""
    n = 256
    k = 2 * np.pi * np.arange(n) / n
    c, s = np.cos(k / 2), np.sin(k / 2)
    den = c * c + 4 * lam * s * s
    g = np.fft.fft(c * c / den).real / n
    r = np.fft.fft(2j * s * c / den).real / n  # exp(ikj) <-> shift by j: coefficient of exp(+ikj)
    J = max(1, int(np.max(np.nonzero(np.abs(g[: n // 2]) + np.abs(r[: n // 2]) > tol)[0])))
    j = np.arange(-J, J + 1)
    return j, g[j % n], r[j % n]


def rings(links):
    """(speed, total weight, sum of w cos 4 alpha) of a set of links"""
    d = {}
    for (x, y), w in links:
        c2 = int(x * x + y * y)
        if c2 == 0:
            continue
        a = d.setdefault(c2, [0.0, 0.0])
        a[0] += w
        a[1] += w * np.cos(4 * np.arctan2(y, x))
    return [(np.sqrt(c), *v) for c, v in sorted(d.items())]


LAT = rings([((1, 0), 1 / 9), ((0, 1), 1 / 9), ((-1, 0), 1 / 9), ((0, -1), 1 / 9), ((1, 1), 1 / 36), ((1, -1), 1 / 36), ((-1, 1), 1 / 36), ((-1, -1), 1 / 36)])


class Radial:
    """matrices of link sums on a radial grid"""

    def __init__(self, N, h, nchi=64):
        self.N, self.h = N, h
        self.r = (np.arange(N) + 0.5) * h
        self.chi = (np.arange(nchi) + 0.5) * np.pi / nchi  # half circle, mirror symmetric
        self.nchi = nchi

    def ops(self, rgs, js, specs):
        """specs: list of (coef over js, out, in, m, part): out s, r, t; in s, r, t, rr, rt; m mode of the argument; part 'iso' or 'an' (then
        m = 0 and the output is the cos 4theta / sin 4theta amplitude); 'cl' suffix of `in`: constant beyond the last point. Returns CSR matrices."""
        N, h = self.N, self.h
        smax = max(abs(j) for j in js) * max(c for c, *_ in rgs)
        B = int(smax / h) + NP + 2
        W = 2 * B + 1
        acc = [np.zeros(N * W) for _ in specs]
        r = self.r[:, None]
        fact = np.array([np.prod([i - k for k in range(NP) if k != i]) for i in range(NP)], float)
        for c, w0, w4 in rgs:
            for ij, j in enumerate(js):
                x, y = r + j * c * np.cos(self.chi), j * c * np.sin(self.chi) * np.ones_like(r)
                rp, th = np.hypot(x, y), np.arctan2(y, x)
                t = rp / h - 0.5
                i0 = np.floor(t).astype(int) - NP // 2 + 1
                u = t - i0
                d = u[..., None] - np.arange(NP)
                # Lagrange weights
                L = np.empty(d.shape)
                for i in range(NP):
                    L[..., i] = np.prod(np.delete(d, i, -1), -1) / fact[i]
                col = i0[..., None] + np.arange(NP)
                neg, over = col < 0, col >= N
                col = np.where(neg, -1 - col, col)
                ccl = np.minimum(col, N - 1)
                row = np.arange(N)[:, None, None]
                flat = row * W + (ccl - row + B)
                inside = ccl - row + B
                assert inside.min() >= 0 and inside.max() < W
                cd, sd = c * np.cos(self.chi - th), c * np.sin(self.chi - th)
                geo = {"s": 1.0, "r": cd, "t": sd, "rr": cd * cd, "rt": cd * sd}
                po = {"s": 1.0, "r": c * np.cos(self.chi), "t": c * np.sin(self.chi)}
                for a, (co, out, inn, m, part) in zip(acc, specs):
                    if co[ij] == 0:
                        continue
                    cl = inn.endswith("cl")
                    ty = inn[:-2] if cl else inn
                    odd = ty in ("r", "t")
                    if part == "iso":
                        cm, sm = np.cos(m * th), np.sin(m * th)
                        tang = ty in ("t", "rt")
                        ang = ((cm if not tang else sm) if out != "t" else (-sm if not tang else cm)) * w0
                    else:
                        ang = (2 * np.cos(4 * self.chi) if out != "t" else -2 * np.sin(4 * self.chi)) * w4
                    v = co[ij] * po[out] * geo[ty] * ang / self.nchi
                    v = np.broadcast_to(v, rp.shape)[..., None] * L
                    if odd:
                        v = np.where(neg, -v, v)
                    if not cl:
                        v = np.where(over, 0.0, v)
                    a += np.bincount(flat.ravel(), v.ravel(), N * W)
        out = []
        off = np.arange(-B, B + 1)
        rows = np.repeat(np.arange(N), W)
        cols = (np.arange(N)[:, None] + off).ravel()
        ok = (cols >= 0) & (cols < N)
        for a in acc:
            M = sps.csr_matrix((a[ok], (rows[ok], cols[ok])), shape=(N, N))
            M.eliminate_zeros()
            out.append(M)
        return out


def solve_banded(blocks, rhs, border=None):
    """block system on one radial grid, unknowns interleaved point by point (banded LU); border: (column, row, corner right-hand side)"""
    n, N = len(blocks), blocks[0][0].shape[0]
    A = sps.bmat(blocks, format="coo")
    f = lambda k: (k % N) * n + k // N  # noqa: E731
    row, col, val, m = f(A.row), f(A.col), A.data, n * N
    b = np.concatenate(rhs)
    p = f(np.arange(m))
    y = np.empty(m + (border is not None))
    y[p] = b
    if border is not None:
        c, r, y[m] = border
        i, k = np.nonzero(c)[0], np.nonzero(r)[0]
        row, col, val = np.concatenate([row, p[i], np.full(len(k), m)]), np.concatenate([col, np.full(len(i), m), p[k]]), np.concatenate([val, c[i], r[k]])
    lu = splu(sps.csc_matrix((val, (row, col))), permc_spec="NATURAL")
    x = lu.solve(y)
    return (x[p], x[m]) if border is not None else (x[p], lambda q, trans="N": _again(lu, p, q, trans))


def _again(lu, p, rhs, trans="N"):
    y = np.empty(len(p))
    y[p] = np.concatenate(rhs)
    return lu.solve(y, trans)[p]


class Drop:
    """force = -g psi sum W e psi(x + e); eps scales the anisotropic part of (force stencil, collision and streaming) separately"""

    def __init__(self, lam, g=-5.5, stencil="0", rmax=100.0, h=0.25, nchi=64, mix=None):
        self.lam, self.g, self.h = lam, g, h
        self.N = N = int(round(rmax / h))
        self.R = R = Radial(N, h, nchi)
        self.r = R.r
        links = [(tuple(e), w) for e, w in force_stencil(stencil)] if mix is None else mix
        self.F = rings(links)
        j, gk, rk = kernels(lam)
        g1 = np.where(j == 0, gk - 1, gk)
        S = {}
        for m, cl in ((0, "cl"), (4, "")):
            for out in ("r", "s") if m == 0 else ("r", "t", "s"):
                k0, k1 = (gk, rk) if out != "s" else (rk / 2, g1 / (2 * lam))  # on 3 e.(F + J); on rho + Lambda s
                for inn in ("r",) if m == 0 else ("r", "t"):
                    S[m, out, inn] = (k0, out, inn, m, "iso")
                S[m, out, "s"] = (k1, out, "s" + cl, m, "iso")
                for inn in ("rr",) if m == 0 else ("rr", "rt"):
                    S[m, out, inn] = (k1, out, inn, m, "iso")
                S[m, out, "ss"] = (k1, out, "s", m, "iso")
        for out in ("r", "t", "s"):
            k0, k1 = (gk, rk) if out != "s" else (rk / 2, g1 / (2 * lam))
            S["an", out, "r"] = (k0, out, "r", 0, "an")
            S["an", out, "s"] = (k1, out, "scl", 0, "an")
            S["an", out, "rr"] = (k1, out, "rr", 0, "an")
            S["an", out, "ss"] = (k1, out, "s", 0, "an")
        keys = list(S)
        self.M = dict(zip(keys, R.ops(LAT, j, [S[k] for k in keys])))
        one = np.array([1.0])
        SF = {(0, "r"): (one, "r", "scl", 0, "iso"), (4, "r"): (one, "r", "s", 4, "iso"), (4, "t"): (one, "t", "s", 4, "iso"), ("an", "r"): (one, "r", "scl", 0, "an"), ("an", "t"): (one, "t", "scl", 0, "an")}
        keys = list(SF)
        self.A = dict(zip(keys, R.ops(self.F, [1], [SF[k] for k in keys])))

    # ---- radial drop
    def base_fields(self, rho):
        psi = 1 - np.exp(-rho)
        A = self.A[0, "r"] @ psi
        return psi, A, -self.g * psi * A

    def base_res(self, rho, J):
        lam, M = self.lam, self.M
        psi, A, F = self.base_fields(rho)
        s = J * F / rho
        mom = 3 * (M[0, "r", "r"] @ (F + J)) - J - M[0, "r", "s"] @ rho - lam * (9 * (M[0, "r", "rr"] @ s) - 3 * (M[0, "r", "ss"] @ s))
        mas = 3 * (M[0, "s", "r"] @ (F + J)) - M[0, "s", "s"] @ rho - lam * (9 * (M[0, "s", "rr"] @ s) - 3 * (M[0, "s", "ss"] @ s))
        return mom, mas

    def base(self, Rd, rl=None, rv=None, width=2.85, tol=1e-12, verbose=False):
        N, r, lam, M = self.N, self.r, self.lam, self.M
        rl, rv = rl or 2.2469, rv or 0.0558
        rho = 0.5 * (rl + rv) - 0.5 * (rl - rv) * np.tanh(2 * (r - Rd) / width)
        J, s0 = np.zeros(N), 0.0
        wt = r * self.h
        mass = rv * r[-1] ** 2 / 2 + (rl - rv) * Rd**2 / 2
        I = sps.identity(N, format="csr")
        dg = sps.diags
        for it in range(60):
            psi, A, F = self.base_fields(rho)
            mom, mas = self.base_res(rho, J)
            res = np.concatenate([mom, mas + s0, [(wt @ rho - mass) / Rd**2]])
            nr = np.abs(res).max()
            if verbose:
                print("  base", it, f"{nr:.2e}", rho[0], rho[-1])
            if nr < tol:
                break
            dpsi = 1 - psi
            dF = -self.g * (dg(dpsi * A) + dg(psi) @ self.A[0, "r"] @ dg(dpsi))
            ds_r = dg(J / rho) @ dF - dg(J * F / rho**2)
            ds_J = dg(F / rho)
            rows = []
            for o in ("r", "s"):
                a, b = 3 * M[0, o, "r"], M[0, o, "s"]
                S = lam * (9 * M[0, o, "rr"] - 3 * M[0, o, "ss"])
                rows.append([a @ dF - b - S @ ds_r, a - (I if o == "r" else 0 * I) - S @ ds_J])
            z = np.zeros(N)
            dx, ds = solve_banded(rows, [-res[:N], -res[N : 2 * N]], (np.concatenate([z, z + 1]), np.concatenate([wt / Rd**2, z]), -res[-1]))
            dx = np.append(dx, ds)
            st = min(1.0, 0.3 / np.abs(dx[:N]).max())
            rho, J, s0 = np.maximum(rho + st * dx[:N], 1e-4), J + st * dx[N : 2 * N], s0 + st * dx[-1]
        self.rho, self.J, self.s0, self.err, self.solver = rho, J, s0, nr, None
        self.psi, self.Apsi, self.F0 = self.base_fields(rho)
        self.Rd = np.sqrt(2 * wt @ (rho - rho[-1]) / (rho[0] - rho[-1]))
        return self

    # ---- fourfold response
    def fourfold(self, force=1.0, coll=1.0):
        N, lam, M = self.N, self.lam, self.M
        dg = sps.diags
        rho, J, F, psi = self.rho, self.J, self.F0, self.psi
        dpsi = 1 - psi
        Fr = -self.g * (dg(dpsi * self.Apsi) + dg(psi) @ self.A[4, "r"] @ dg(dpsi))
        Ft = -self.g * dg(psi) @ self.A[4, "t"] @ dg(dpsi)
        fr, ft = -self.g * psi * (self.A["an", "r"] @ psi) * force, -self.g * psi * (self.A["an", "t"] @ psi) * force
        s = J * F / rho
        I = sps.identity(N, format="csr")
        rows, rhs = [], []
        for o in ("r", "t", "s"):
            ar, at = 3 * M[4, o, "r"], 3 * M[4, o, "t"]
            Srr, Srt, Sss, b = lam * 9 * M[4, o, "rr"], lam * 9 * M[4, o, "rt"], lam * 3 * M[4, o, "ss"], M[4, o, "s"]
            # s1 = [9 (e.J1)(e.F0) + 9 (e.J0)(e.F1) - 3 (J1.F0 + J0.F1)]/rho0 - rho1 s0/rho0
            onJr = lambda X: (Srr - Sss) @ X  # noqa: E731,B023
            onJt = lambda X: Srt @ X  # noqa: E731,B023
            JF, FF = dg(J / rho), dg(F / rho)
            Lr = ar @ Fr + at @ Ft - b - onJr(JF @ Fr) - onJt(JF @ Ft) + onJr(dg(s / rho))
            LJr = ar - onJr(FF) - (I if o == "r" else 0 * I)
            LJt = at - onJt(FF) - (I if o == "t" else 0 * I)
            rows.append([Lr, LJr, LJt])
            src = ar @ fr + at @ ft - onJr(JF @ fr) - onJt(JF @ ft)
            src = src + coll * (3 * (M["an", o, "r"] @ (F + J)) - M["an", o, "s"] @ rho - lam * (9 * (M["an", o, "rr"] @ s) - 3 * (M["an", o, "ss"] @ s)))
            rhs.append(-src)
        if getattr(self, "solver", None) is None:
            x, self.solver = solve_banded(rows, rhs)
        else:
            x = self.solver(rhs)
        return self.measure(x)

    def measure(self, x, far=14.0, near=8.0, gap=5.0):
        """equimolar amplitude as on the drops; fluxes and velocities from the mode-4 Stokes solutions, extrapolated to R"""
        N, r, h, R, lam = self.N, self.r, self.h, self.Rd, self.lam
        r4, Jr, Jt = x[:N], x[N : 2 * N], x[2 * N :]
        k = (r > R - min(far, R - 2)) & (r < R + far)
        i, o = k & (r < R - near), k & (r > R + near)
        X, Y = (r / R) ** 4, (r / R) ** -4.0
        bulk = np.where(r < R, (r4[i] @ X[i]) / (X[i] @ X[i]) * X, (r4[o] @ Y[o]) / (Y[o] @ Y[o]) * Y)
        drho = self.rho[i].mean() - self.rho[o].mean()
        a4 = ((r4 - bulk) * r)[k].sum() * h / (drho * R**2)
        q = 2 * lam  # tau+ = 1
        out = dict(R=float(R), a4=float(a4), Lambda=lam)
        for side, sel, pw in (("l", r < R - gap, (4, 6)), ("v", (r > R + gap) & (r < 2.5 * R), (-4, -2))):
            z = r[sel] / R
            wg = np.exp(-np.abs(r[sel] - R) / 10)
            # psi = f(r) sin 4 theta: u_r = 4 f/r, u_t = -f'
            C = np.concatenate([np.stack([4 * z ** (p - 1) for p in pw], 1) * wg[:, None], np.stack([-p * z ** (p - 1) for p in pw], 1) * wg[:, None]])
            c = np.linalg.lstsq(C, np.concatenate([Jr[sel] * wg, Jt[sel] * wg]), rcond=None)[0]
            out["m_" + side], out["t_" + side] = float(q * 4 * c.sum()), float(-q * np.dot(pw, c))
        out["m"] = 0.5 * (out["m_l"] + out["m_v"])
        self.x4 = x
        return out


# model: stencil, G, densities to start from, width to start from
MODELS = {
    "G-5.5": ("0", -5.5, 2.247, 0.0558, 2.85), "G-5.0": ("0", -5.0, 1.888, 0.119, 3.3), "G-5.8": ("0", -5.8, 2.449, 0.0315, 2.6), "G-5.25": ("0", -5.25, 2.073, 0.084, 3.0),
    "6": ("6", -5.5, 2.25, 0.0625, 3.0), "8": ("8", -5.5, 2.27, 0.073, 3.5), "6p": ("6p", -5.5, 2.25, 0.0625, 3.0), "8p": ("8p", -5.5, 2.27, 0.073, 3.5),
    "m-0.5": ("m-0.5", -5.5, 2.265, 0.0545, 2.75), "m0.5": ("m0.5", -5.5, 2.26, 0.06, 2.9), "m1": ("6", -5.5, 2.25, 0.0625, 3.0), "m2": ("m2", -5.5, 2.29, 0.0688, 3.1),
    "bubble": ("0", -5.5, 0.0558, 2.247, 2.85), "truncated": ("m-0.5", -5.5, 2.38, 0.042, 2.4),
}
S6 = 1 / 6


def on_nodes(d, shifts=16, amplitude=0.01):
    """a4 of the density contour of the calculated drop, read from the values at the lattice nodes as on the simulated drops (analysis/an.py: cubic splines),
    averaged over the position of the interface between the nodes (the profile shifted by 0 to 1 lattice units), minus the a4 of the exact contour: value for the
    round drop plus the part linear in the deformation, from a deformation of +-<amplitude> lattice units (the calculated density is linear in it)"""
    sys.path.insert(0, str(ROOT / "analysis"))
    from an import measure

    even = lambda y: CubicSpline(np.r_[-d.r[:8][::-1], d.r], np.r_[y[:8][::-1], y])  # noqa: E731
    r0, r4, L = even(d.rho), even(d.x4[: d.N]), int(2 * d.Rd + 30) // 2 * 2
    y, x = np.mgrid[0:L, 0:L] - L // 2
    r, c4, out = np.hypot(x, y), np.cos(4 * np.arctan2(y, x)), []
    exact = -float(r4(d.Rd) / r0(d.Rd, 1))  # displacement of the contour, lattice units
    f = amplitude / max(abs(exact), amplitude)
    for s in np.arange(shifts) / shifts:
        q = np.minimum(np.abs(r - s), d.r[-1] - 1)
        p, m = (measure(r0(q) + e * f * r4(q) * c4)["a4"] for e in (1, -1))
        out.append((p + m) / 2 + ((p - m) / 2 / f - exact / (d.Rd + s)))
    return float(np.mean(out))


def drop(model, lam, Rd, tries=3, nodes=False):
    """round drop of equimolar radius Rd and its fourfold response, split into the parts due to the force stencil (F) and to the collision and streaming (C);
    nodes: with the difference between the contour read at the lattice nodes and the exact contour"""
    st, g, rl, rv, w = MODELS[model]
    mix = None
    if model == "truncated":  # the stencil that solver/sc2d.c applied for FORCE_MIX = -0.5: the negative weight left out
        mix = [(tuple(e), x) for e, x in force_stencil(st) if x > 0]
    d = Drop(lam, g=g, stencil=st, rmax=4 * Rd + 20, nchi=20 if Rd < 100 else 12, mix=mix)
    R0 = Rd
    for _ in range(tries):
        d.base(R0, rl, rv, w)
        if abs(d.Rd - Rd) < 1e-3:
            break
        R0 += Rd - d.Rd
    F, C = d.fourfold(1, 0), d.fourfold(0, 1)
    o = d.fourfold()
    # density contour at the equimolar radius, for the data measured on contours
    c = float(-CubicSpline(d.r, d.x4[: d.N])(d.Rd) / CubicSpline(d.r, d.rho)(d.Rd, 1) / d.Rd)
    p = lambda r: r / 3 + g * (1 - np.exp(-r)) ** 2 / 6  # noqa: E731
    if nodes:
        o["nodes"] = on_nodes(d)
    return dict(o, model=model, aF=F["a4"], aC=C["a4"], mF=F["m"], mC=C["m"], contour=c, sigma=float(d.Rd * (p(d.rho[0]) - p(d.rho[-1]))), rho_in=float(d.rho[0]), rho_out=float(d.rho[-1]), err=float(d.err))


def _drop(a):
    return drop(*a[:3], tries=1 if a[2] > 200 else 3)


def limit(v, key):
    """value and slope at 1/R = 0 from the radii 60-340"""
    x = np.array([(1 / o["R"], o[key]) for o in v if o["R"] > 55 and o.get("grid") == "limit"])
    return [float(c) for c in np.polyfit(x[:, 0], x[:, 1], 3)[::-1][:2]]


def scan():
    """all comparisons with stored drops, and the predictions for models without drops"""
    D = ROOT / "data"
    J = lambda f: json.load(open(D / "closure" / f))  # noqa: E731
    fix = lambda x: S6 if abs(x - 0.1667) < 1e-3 else x  # noqa: E731
    cases, jobs = [], []
    for f in J("symmetric_drops.json")["fits"]:
        if f["set"] == "slow":
            cases.append(dict(kind="large", model=f"G{f['G']}", Lambda=fix(f["Lambda"]), R=f["R"], a4=[a / r for a, r in zip(f["aeqR"], f["R"])], se=f["Beq_se_pts"], m=f["m"], B=f["B_flux_pred"]))
    for f in J("stencil_drops.json")["fits"]:
        cases.append(dict(kind="large", model=f["stencil"], Lambda=fix(f["Lambda"]), R=f["R"], a4=f["B"]["y"], se=f["B"]["se"], m=f["m"]["y"], B=f["B_pred"]))
    for f in J("symmetric_map.json")["fits"]:
        cases.append(dict(kind="small", model=f"G{f['G']}", Lambda=fix(f["Lambda"]), R=f["R"], a4=[a / r for a, r in zip(f["a4R"], f["R"])]))
    for f in J("bubbles_corrected.json")["rows"]:
        cases.append(dict(kind="bubble", model="bubble", Lambda=fix(f["Lambda"]), R=f["R"], a4=[a / r for a, r in zip(f["a4R"], f["R"])], se=[a / r for a, r in zip(f["a4R_se"], f["R"])], m=f["m"]))
    runs = [json.loads(x) for q in ("mix", "map2") for x in open(D / q / "map.jsonl")]
    for model, sel in (("m-0.5", lambda r: r.get("mix") == -0.5), ("truncated", lambda r: r.get("mix") == -0.5), ("m0.5", lambda r: r.get("mix") == 0.5), ("m1", lambda r: r.get("variant") == "stencil6")):
        v = [r for r in runs if sel(r) and r["lam"] == 0.25]
        g = [[r for r in v if r["rt"] == t] for t in sorted({r["rt"] for r in v})]
        cases.append(dict(kind="mix", model=model, Lambda=0.25, R=[float(np.mean([r["Req"] for r in q])) for q in g], a4=[float(np.mean([r["a4R"] / r["Req"] for r in q])) for q in g]))
    for model, lam in (("m-0.5", 0.25), ("m2", 0.125), ("m2", 0.25), ("G-5.25", 0.08), ("G-5.25", 0.6)):
        cases.append(dict(kind="blind", model=model, Lambda=lam, R=[14.0, 20.0, 30.0, 40.0, 60.0]))
    for lam in (0.125, 0.25):
        cases.append(dict(kind="wide", model="G-5.5", Lambda=lam, R=[13.0, 16.0, 20.0, 25.0, 30.0, 40.0, 60.0, 90.0, 140.0, 200.0, 300.0]))
    grid = [60.0, 90.0, 140.0, 220.0, 340.0]
    for c in cases:
        c["n"] = len(c["R"]) + (len(grid) if c["kind"] in ("large", "blind") else 0)
        jobs += [(c["model"], c["Lambda"], r) for r in c["R"]] + ([(c["model"], c["Lambda"], r) for r in grid] if c["n"] > len(c["R"]) else [])
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(_drop, jobs))
    i = 0
    for c in cases:
        v = res[i : i + c.pop("n")]
        i += len(v)
        k = len(c["R"])
        c["theory"] = v[:k]
        if len(v) > k:
            for o in v[k:]:
                o["grid"] = "limit"
            c["limit"] = {q: limit(v[k:], q) for q in ("aF", "aC", "a4", "mF", "mC")}
    json.dump(cases, open(D / "closure/round_drop.json", "w"), indent=1)


def flat():
    """B from flat interfaces for the blind cases, added to the scan"""
    import zero_formula as zf

    P = ROOT / "data/closure/round_drop.json"
    cases = json.load(open(P))
    for c in cases:
        if c["kind"] == "blind":
            st, g, rl, rv, w = MODELS[c["model"]]
            zf.CASES[st] = (st, g, 1 / 3, 1, rl, rv, 96, 0.25, w)
            c["B"] = zf.flux((st, c["Lambda"]))["B"]
    json.dump(cases, open(P, "w"), indent=1)


def report():
    cases = json.load(open(ROOT / "data/closure/round_drop.json"))
    E, X, Y = [], [], []
    for c in cases:
        R = np.array(c["R"])
        T = c["theory"]
        key = "a4" if c["kind"] in ("large", "blind", "wide") else "contour"
        a = np.array([o[key] for o in T])
        if "B" in c:
            a = a - c["limit"]["a4"][0] + c["B"]
        line = f"{c['kind']:6s} {c['model']:9s} Lambda {c['Lambda']:.4f} a4R theory {(a * R).round(4)}"
        if "a4" in c:
            y = np.array(c["a4"])
            line += f" drops {(y * R).round(4)}"
            if c["kind"] == "large":
                E, X, Y = E + list(a - y), X + list(R * (a - c["B"])), Y + list(R * (y - c["B"]))
            else:
                line += f"; A {np.polyfit(R, a * R, 1)[1]:.4f} / {np.polyfit(R, y * R, 1)[1]:.4f}"
        if "limit" in c:
            q = c["limit"]
            line += f"; B_F {q['aF'][0] * 1e4:+.2f} B_C {q['aC'][0] * 1e4:+.2f} sum {q['a4'][0] * 1e4:+.2f} flat {c.get('B', np.nan) * 1e4:+.2f}e-4, slopes {q['aF'][1]:+.4f} {q['aC'][1]:+.4f}"
        print(line)
    E, X, Y = map(np.array, (E, X, Y))
    print(f"{len(E)} large-drop averages: rms difference of a4 {np.sqrt((E**2).mean()):.2e}, largest {abs(E).max():.2e}; finite-size part R(a4 - B): rms {np.sqrt(((X - Y) ** 2).mean()):.4f}, range {Y.min():+.3f} to {Y.max():+.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["scan"]:
        scan(), flat(), report()
    elif a[:1] == ["report"]:
        report()
    else:
        o = drop(a[0], float(a[1]), float(a[2]))
        print(f"R {o['R']:.3f} a4R {o['a4'] * o['R']:+.5f} (force {o['aF'] * o['R']:+.5f}, collision {o['aC'] * o['R']:+.5f}), flux m {o['m']:+.3e} at tau+ = 1, contour a4R {o['contour'] * o['R']:+.5f}")
