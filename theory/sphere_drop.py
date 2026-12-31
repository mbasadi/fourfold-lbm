"""Cubic deformation of a sphere of any radius (D3Q19): the expansion of round_drop.py in the lattice anisotropy, in three dimensions.

Averaged over the orientation of the lattice, the link sums of Prop. 1 are isotropic operators, and the averaged equations have a radial drop
rho0(r), J0(r) for every radius. The degree-4 part of each link sum, sum_i w_i P4(n.e_i) = kappa K(n) with K the cubic harmonic of unit mean
square, acts on the radial drop as a source. The response (rho4 K, Jr K n + Jt grad K), grad on the unit sphere, solves a linear radial problem
with the averaged operators. The radius enters exactly; no input from drops.

For a direction d at the angle chi from n and a point x' = x + j c d at the angle th from n (Funk-Hecke, average over the azimuth):
<Y(n')> = P4(th) Y, <t Y(n')> = -P4'(th)/20 grad Y, <dY/dth(n')> = P4'(th) Y, <t dY/dth(n')> = -P4''(th)/20 grad Y  (' = d/dth).

sphere_drop.py check | scan | report"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sps
from scipy.interpolate import CubicSpline

import round_drop as rd
from flat1d import E3, W3

ROOT = Path(__file__).resolve().parents[1]
NP = rd.NP
KAXIS = 5 * np.sqrt(21) / 4 * 2 / 5  # K at (1, 0, 0)


def P4(t):
    m = np.cos(t)
    return (35 * m**4 - 30 * m**2 + 3) / 8


def dP4(t):
    m, s = np.cos(t), np.sin(t)
    return -s * (35 * m**3 - 15 * m) / 2


def ddP4(t):
    m, s = np.cos(t), np.sin(t)
    return -m * (35 * m**3 - 15 * m) / 2 + s * s * (105 * m**2 - 15) / 2


def rings(links):
    """(speed, total weight, kappa) of a set of links"""
    d = {}
    for e, w in links:
        c2 = int(np.dot(e, e))
        if c2:
            a = d.setdefault(c2, [0.0, 0.0])
            a[0] += w
            a[1] += w * P4(np.arccos(np.clip(e[0] / np.sqrt(c2), -1, 1))) / KAXIS
    return [(np.sqrt(c), *v) for c, v in sorted(d.items())]


LAT = rings(list(zip(E3, W3)))


class Radial3(rd.Radial):
    def __init__(self, N, h, nchi=24):
        self.N, self.h = N, h
        self.r = (np.arange(N) + 0.5) * h
        mu, wg = np.polynomial.legendre.leggauss(nchi)
        self.chi, self.wchi, self.nchi = np.arccos(mu), wg / 2, nchi

    def ops(self, rgs, js, specs):
        N, h = self.N, self.h
        smax = max(abs(j) for j in js) * max(c for c, *_ in rgs)
        B = int(smax / h) + NP + 2
        W = 2 * B + 1
        acc = [np.zeros(N * W) for _ in specs]
        r = self.r[:, None]
        chi = self.chi
        fact = np.array([np.prod([i - k for k in range(NP) if k != i]) for i in range(NP)], float)
        for c, w0, w4 in rgs:
            for ij, j in enumerate(js):
                x, y = r + j * c * np.cos(chi), j * c * np.sin(chi) * np.ones_like(r)
                rp, th = np.hypot(x, y), np.arctan2(y, x)
                t = rp / h - 0.5
                i0 = np.floor(t).astype(int) - NP // 2 + 1
                d = (t - i0)[..., None] - np.arange(NP)
                L = np.empty(d.shape)
                for i in range(NP):
                    L[..., i] = np.prod(np.delete(d, i, -1), -1) / fact[i]
                col = i0[..., None] + np.arange(NP)
                neg, over = col < 0, col >= N
                col = np.where(neg, -1 - col, col)
                ccl = np.minimum(col, N - 1)
                row = np.arange(N)[:, None, None]
                inside = ccl - row + B
                assert inside.min() >= 0 and inside.max() < W
                flat = row * W + inside
                cd, sd = c * np.cos(chi - th), c * np.sin(chi - th)
                geo = {"s": 1.0, "r": cd, "t": sd, "rr": cd * cd, "rt": cd * sd}
                po = {"s": 1.0, "r": c * np.cos(chi), "t": c * np.sin(chi)}
                for a, (co, out, inn, m, part) in zip(acc, specs):
                    if co[ij] == 0:
                        continue
                    cl = inn.endswith("cl")
                    ty = inn[:-2] if cl else inn
                    if part == "iso" and m == 0:
                        ang = np.ones_like(th) * w0
                    elif part == "iso":
                        f = {(0, 0): P4, (0, 1): dP4, (1, 0): lambda q: -dP4(q) / 20, (1, 1): lambda q: -ddP4(q) / 20}[int(out == "t"), int(ty in ("t", "rt"))]
                        ang = f(th) * w0
                    else:
                        ang = (9 * P4(chi) if out != "t" else -9 * dP4(chi) / 20) * w4
                    v = np.broadcast_to(co[ij] * po[out] * geo[ty] * ang * self.wchi, rp.shape)[..., None] * L
                    if ty in ("r", "t"):
                        v = np.where(neg, -v, v)
                    if not cl:
                        v = np.where(over, 0.0, v)
                    a += np.bincount(flat.ravel(), v.ravel(), N * W)
        out = []
        off = np.arange(-B, B + 1)
        rows, cols = np.repeat(np.arange(N), W), (np.arange(N)[:, None] + off).ravel()
        ok = (cols >= 0) & (cols < N)
        for a in acc:
            M = sps.csr_matrix((a[ok], (rows[ok], cols[ok])), shape=(N, N))
            M.eliminate_zeros()
            out.append(M)
        return out


class Sphere(rd.Drop):
    """the matrices of round_drop.Drop on the D3Q19 lattice; the equations themselves are the same"""

    def __init__(self, lam, g=-5.5, rmax=80.0, h=0.25, nchi=24):
        save = rd.Radial, rd.rings, rd.LAT
        rd.Radial, rd.rings, rd.LAT = Radial3, rings, LAT
        try:
            super().__init__(lam, g=g, rmax=rmax, h=h, nchi=nchi, mix=list(zip(E3, W3)))
        finally:
            rd.Radial, rd.rings, rd.LAT = save

    def base(self, Rd, width=2.85, tol=1e-12, verbose=False):
        """the density at r = Rd is held at 1.15 in place of the mass: at a fixed mass a small sphere in a wide shell of vapor would evaporate"""
        N, r, lam, M = self.N, self.r, self.lam, self.M
        rl, rv = 2.247 + 0.65 / Rd, 0.0558 + 0.105 / Rd  # start: Laplace pressure
        i0 = int(np.floor(Rd / self.h - 0.5)) - 3
        pin = np.zeros(N)
        pin[i0 : i0 + 8] = [np.prod([(Rd - r[i0 + k]) / (r[i0 + i] - r[i0 + k]) for k in range(8) if k != i]) for i in range(8)]
        rho = 0.5 * (rl + rv) - 0.5 * (rl - rv) * np.tanh(2 * (r - Rd) / width)
        J, s0 = np.zeros(N), 0.0
        wt = r**2 * self.h
        I = sps.identity(N, format="csr")
        dg = sps.diags
        for it in range(80):
            psi, A, F = self.base_fields(rho)
            mom, mas = self.base_res(rho, J)
            res = np.concatenate([mom, mas + s0, [pin @ rho - 1.15]])
            nr = np.abs(res).max()
            if verbose:
                print("  base", it, f"{nr:.2e}", rho[0], rho[-1], s0)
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
            dx, ds = rd.solve_banded(rows, [-res[:N], -res[N : 2 * N]], (np.concatenate([z, z + 1]), np.concatenate([pin, z]), -res[-1]))
            st = min(1.0, 0.3 / np.abs(dx[:N]).max())
            rho, J, s0 = np.maximum(rho + st * dx[:N], 1e-4), J + st * dx[N : 2 * N], s0 + st * ds
        self.rho, self.J, self.s0, self.err, self.solver = rho, J, s0, nr, None
        self.psi, self.Apsi, self.F0 = self.base_fields(rho)
        self.Rd = (3 * wt @ (rho - rho[-1]) / (rho[0] - rho[-1])) ** (1 / 3)
        return self

    def measure(self, x, far=14.0, near=8.0):
        """c4 of the equimolar surface (bulk fields r^4 and r^-5 removed) and of the density contour at the equimolar radius"""
        N, r, h, R = self.N, self.r, self.h, self.Rd
        r4 = x[:N]
        k = (r > R - min(far, R - 2)) & (r < R + far)
        near = min(near, 0.6 * R)
        i, o = k & (r < R - near), k & (r > R + near)
        X, Y = (r / R) ** 4, (r / R) ** -5.0
        bulk = np.where(r < R, (r4[i] @ X[i]) / (X[i] @ X[i]) * X, (r4[o] @ Y[o]) / (Y[o] @ Y[o]) * Y)
        drho = self.rho[i].mean() - self.rho[o].mean()
        ceq = ((r4 - bulk) * r**2)[k].sum() * h / (drho * R**3)
        con = float(-CubicSpline(r, r4)(R) / CubicSpline(r, self.rho)(R, 1) / R)
        self.x4 = x
        # vapor flow at R times the viscosity (nu q = Lambda/3): Stokes flow r^-6, r^-4 fitted outside the layer
        q = (r > R + 5) & (r < 2.5 * R)
        z, wg = r[q] / R, np.exp(-(r[q] - R) / 10)
        C = np.concatenate([np.stack([-5 * z**-6, z**-4], 1) * wg[:, None], np.stack([z**-6, -0.1 * z**-4], 1) * wg[:, None]])
        c = np.linalg.lstsq(C, np.concatenate([x[N : 2 * N][q], x[2 * N :][q]]) * np.tile(wg, 2), rcond=None)[0]
        m, t = self.lam / 3 * (-5 * c[0] + c[1]), self.lam / 3 * (c[0] - 0.1 * c[1])
        return dict(R=float(R), a4=float(ceq), contour=con, Lambda=self.lam, m_v=float(m), t_v=float(t))


def on_nodes(d, shifts=8, amplitude=0.01, count=4000):
    """c4 of the density contour of the calculated sphere, read from the values at the lattice nodes as on the simulated spheres (analysis/an3d_sym.py), averaged
    over the position of the interface between the nodes, minus the c4 of the exact contour; as on_nodes in theory/round_drop.py"""
    sys.path.insert(0, str(ROOT / "analysis"))
    from an3d_sym import measure

    even = lambda y: CubicSpline(np.r_[-d.r[:8][::-1], d.r], np.r_[y[:8][::-1], y])  # noqa: E731
    r0, r4, M = even(d.rho), even(d.x4[: d.N]), int(d.Rd + 18)
    g = np.arange(M, dtype=float) ** 2
    r = np.sqrt(g[:, None, None] + g[None, :, None] + g[None, None, :])
    q = g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2
    Y = 5 * np.sqrt(21) / 4 * (q / np.maximum(r, 1) ** 4 - 0.6)
    exact = -float(r4(d.Rd) / r0(d.Rd, 1))
    f, out = amplitude / max(abs(exact), amplitude), []
    for s in np.arange(shifts) / shifts:
        x = np.minimum(np.abs(r - s), d.r[-1] - 1)
        a, b = r0(x), f * r4(x) * Y
        p, m = (measure(a + e * b, count)["c4"] for e in (1, -1))
        out.append((p + m) / 2 + ((p - m) / 2 / f - exact / (d.Rd + s)))
    return float(np.mean(out))


def drop(lam, Rd, g=-5.5, h=0.25, nchi=24, rmax=None, tries=3, nodes=False):
    d = Sphere(lam, g=g, h=h, nchi=nchi, rmax=rmax or 4 * Rd + 20)
    R0 = Rd
    for _ in range(tries):
        d.base(R0)
        if abs(d.Rd - Rd) < 1e-3:
            break
        R0 += Rd - d.Rd
    F, C = d.fourfold(1, 0), d.fourfold(0, 1)
    o = d.fourfold()
    p = lambda r: r / 3 + g * (1 - np.exp(-r)) ** 2 / 6  # noqa: E731
    if nodes:
        o["nodes"] = on_nodes(d)
    return dict(o, cF=F["contour"], cC=C["contour"], sigma=float(d.Rd * (p(d.rho[0]) - p(d.rho[-1])) / 2), rho_in=float(d.rho[0]), rho_out=float(d.rho[-1]), err=float(d.err), s0=float(d.s0))


def check():
    for kw in ({}, dict(nchi=36), dict(h=0.2), dict(rmax=100)):
        print(kw, drop(0.25, 13.0, **kw))


def operators():
    """the averaged operators against sums over the 18 links: smooth fields, random directions (anisotropic part) and random orientations (averaged part)"""
    rng = np.random.default_rng(1)
    h, N = 0.25, 160
    rad = Radial3(N, h)
    s, vr, vt = (lambda r: np.exp(-((r - 9) ** 2) / 8)), (lambda r: r * np.exp(-((r - 8) ** 2) / 12) / 9), (lambda r: r * np.exp(-((r - 10) ** 2) / 10) / 9)
    e, w = E3[1:].astype(float), W3[1:]
    K = lambda n: 5 * np.sqrt(21) / 4 * ((n**4).sum(-1) - 0.6)  # noqa: E731

    def gK(n):
        g = 5 * np.sqrt(21) * n**3
        return g - (g * n).sum(-1)[..., None] * n

    one, js, k = np.array([1.0]), [1], 40  # r = 10.125
    r0 = rad.r[k]
    worst = 0.0
    # anisotropic part: radial scalar and radial vector fields; projection on K, grad K (mean square 20)
    for inn in ("s", "r", "rr"):
        M = dict(zip("srt", rad.ops(LAT, js, [(one, o, inn, 0, "an") for o in "srt"])))
        prof = {"s": s, "r": vr, "rr": s}[inn](rad.r)
        mu, wm = np.polynomial.legendre.leggauss(24)
        ph = (np.arange(48) + 0.5) * 2 * np.pi / 48
        q = np.stack([(np.sqrt(1 - mu**2)[:, None] * np.cos(ph)), (np.sqrt(1 - mu**2)[:, None] * np.sin(ph)), np.repeat(mu[:, None], 48, 1)], -1).reshape(-1, 3)
        wq = np.repeat(wm / 2 / 48, 48)
        xq = r0 * q[:, None, :] + e
        rq = np.linalg.norm(xq, axis=-1)
        fq = {"s": s(rq), "r": vr(rq) * (xq * e).sum(-1) / rq, "rr": s(rq) * ((xq * e).sum(-1) / rq) ** 2}[inn]
        A, V = (w * fq).sum(-1), (w[:, None] * e * fq[..., None]).sum(1)
        ex = {"s": wq @ (A * K(q)), "r": wq @ ((V * q).sum(-1) * K(q)), "t": wq @ (V * gK(q)).sum(-1) / 20}
        for o in "srt":
            got = (M[o] @ prof)[k]
            worst = max(worst, abs(got - ex[o]))
            print("anisotropic", inn, "->", o, f"{got:+.9f} {ex[o]:+.9f}")
    # averaged part: field of degree 4 with all three input types, lattice turned at random
    Q = np.linalg.qr(rng.normal(size=(40000, 3, 3)))[0]
    n0 = np.array([0.48, 0.6, 0.64])
    eo = np.einsum("aij,kj->aki", Q, e)
    x = r0 * n0 + eo
    rp = np.linalg.norm(x, axis=-1)
    u = x / rp[..., None]
    fr, ft = (eo * u).sum(-1), (eo * gK(u)).sum(-1)
    for inn, f in (("s", s(rp) * K(u)), ("r", vr(rp) * fr * K(u)), ("t", vt(rp) * ft), ("rr", s(rp) * fr**2 * K(u)), ("rt", s(rp) * fr * ft)):
        M = dict(zip("srt", rad.ops(LAT, js, [(one, o, inn, 4, "iso") for o in "srt"])))
        prof = {"s": s, "r": vr, "t": vt, "rr": s, "rt": s}[inn](rad.r)
        A, V = (w * f).sum(-1), (w[:, None] * eo * f[..., None]).sum(1)
        g = gK(n0)
        for o, y in (("s", A / K(n0)), ("r", V @ n0 / K(n0)), ("t", V @ g / (g @ g))):
            got = (M[o] @ prof)[k]
            se = y.std() / np.sqrt(len(y))
            print("averaged   ", inn, "->", o, f"{got:+.6f} {y.mean():+.6f} +- {se:.6f}", "" if abs(got - y.mean()) < 4 * se + 1e-9 else "  <-- differs")
    print("largest difference, anisotropic part", worst)


def _drop(a):
    return drop(*a)


def box(o, L, cells={}):  # noqa: B006
    """change of c4 by the periodic images in a cubic box of side L (theory/sphere_box.py)"""
    import sphere_box as sb

    h = round(L / 2 / o["R"], 3)
    if h not in cells:
        cells[h] = sb.cell(h)[0]
    return sb.shift(o["m_v"], o["t_v"], o["sigma"], cells[h])


def scan():
    """the stored spheres and the limit of large radius -> data/closure/sphere_drop.json"""
    D = ROOT / "data"
    S = json.load(open(D / "closure/closure3d_full_summary.json"))
    runs = [json.loads(x) for q in ("map3d", "map3d26") for x in open(D / q / "map.jsonl")]
    cases, jobs = [], []
    for lam, B in zip(S["Lambda"], S["c4_pred"]):
        c = dict(Lambda=lam, B_flat=B, R=[], c4R=[], se=[])
        for rt in sorted({r["rt"] for r in runs if abs(r["lam"] - lam) < 1e-6}):
            v = sorted((r for r in runs if abs(r["lam"] - lam) < 1e-6 and r["rt"] == rt), key=lambda r: r["r0"])
            y = np.array([r["c4R"] for r in v])
            c.setdefault("box", []).append(v[0]["box"])
            c["R"].append(float(np.mean([r["Req"] for r in v])))
            c["c4R"].append(float(y.mean()))
            c["se"].append(float(abs(y[::2].mean() - y[1::2].mean()) / 2))  # two interleaved pairs, half a lattice unit apart
        cases.append(c)
        jobs += [(lam, r) for r in c["R"] + [60.0, 90.0, 140.0, 220.0, 340.0]]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(_drop, jobs))
    for c in cases:
        k = len(c["R"])
        c["theory"], c["large"] = res[:k], res[k : k + 5]
        res = res[k + 5 :]
        c["box_shift"] = [box(o, L) for o, L in zip(c["theory"], c["box"])]
        c["limit"] = {q: [float(v) for v in np.polyfit([1 / o["R"] for o in c["large"]], [o[q] for o in c["large"]], 3)[::-1][:2]] for q in ("contour", "a4", "cF", "cC")}
    json.dump(cases, open(D / "closure/sphere_drop.json", "w"), indent=1)


def report():
    """the exact contour of the calculated density; with the contour read at the lattice nodes: scripts/sphere_nodes.py"""
    cases = json.load(open(ROOT / "data/closure/sphere_drop.json"))
    lam = np.array([c["Lambda"] for c in cases])
    zero = lambda y: float(np.interp(0, y, lam))  # noqa: E731
    fit = lambda R, y: float((y[1] - y[0]) / (R[1] - R[0]))  # noqa: E731
    E, bd, bt, b1, bm = [], [], [], [], []
    for c in cases:
        R, y = np.array(c["R"]), np.array(c["c4R"])
        t1 = np.array([o["contour"] for o in c["theory"]]) * R
        t = t1 + (c["B_flat"] - c["limit"]["contour"][0]) * R
        E += list((y - t) / R)
        bd.append(fit(R, y))
        bt.append(fit(R, t))
        b1.append(fit(R, t1))
        bm.append(np.mean(c["B_flat"] + ((y - t) / R)[R > 18]))
        print(f"Lambda {c['Lambda']:.2f} R {R.round(1)} c4R drops {y.round(4)} +- {np.round(c['se'], 4)} theory {t.round(4)} (first order alone {t1.round(4)}); B flat {c['B_flat'] * 1e4:+.2f} first order {c['limit']['contour'][0] * 1e4:+.2f}, from drops minus finite-size part {bm[-1] * 1e4:+.2f}e-4; two-radius fit: drops {bd[-1] * 1e4:+.2f} theory {bt[-1] * 1e4:+.2f}e-4")
    print("effect of the periodic images on c4: %.2f to %.2fe-4" % tuple(1e4 * f(v for c in cases for v in c["box_shift"]) for f in (min, max)))
    print("c4 drops - theory: mean %.2fe-4, rms %.2fe-4, max %.2fe-4" % (1e4 * np.mean(E), 1e4 * np.sqrt(np.mean(np.square(E))), 1e4 * np.abs(E).max()))
    print("zero: two-radius fit of the drops %.3f, of the theory %.3f (first order alone %.3f); flat interfaces %.3f, first order at large R %.3f, drops minus finite-size part %.3f" % (zero(bd), zero(bt), zero(b1), zero([c["B_flat"] for c in cases]), zero([c["limit"]["contour"][0] for c in cases]), zero(bm)))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
