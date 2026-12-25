"""The force source without its second-order moment (Buick and Greated), G = -5.5. Three statements (drops at tau_+ = 4):
 1. Resistance. With the Guo source an axis-normal interface that carries the reduced flux J obeys the exact first integral
       rho_n/3 + (G/12) psi_n (psi_{n+1} + psi_{n-1}) + 2 Lambda J F_n/rho_n = const,
    whose last term is the viscous normal stress. Weighted with (psi_{n+1} - psi_{n-1})/psi_n and summed over the interface it gives
       K Lambda = G c_l^2 ln(psi_l/psi_v) / (6 sum_n F_n^2/(rho_n psi_n^2)),   static profile only (function resistance).
 2. Without the second-order moment that term is absent and a uniform flux solves the steady equations at no cost: 1/K = 0.
 3. On a drop the liquid next to the interface then has the density rho*(theta) + Gamma0 kappa(theta) at every orientation, with
    kappa_4 = 15 a4/R, and the bulk viscosity alone limits the flow. Outer Stokes flow with continuous mass flux: tangential amplitude -m/4,
    R p_{4,l} = -7.5 nu m. With a4 = -nu m/sigma:  nu m/R = rho*_4/(15 Gamma0/sigma - 7.5/c_l^2):  a4 grows in proportion to R.
    At finite amplitude (15 a4 is the relative variation of the curvature) the same balance is solved for the closed curve (function shape).
Usage: first_order_source.py [DIR]  (DIR: fields first<tau>_G-5.5_L<Lambda>_R<R>_k<k>.bin of scripts/symmetric_jobs.py) -> data/closure/first_order_source.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scipy.optimize import brentq, least_squares

import cflat
import closure_predict as cp
from closure_cont import THETAS
from flat1d import Flat, psi
from o1_outer import amp_c, ext_even, g

ROOT = Path(__file__).resolve().parents[1]
OUT, NU, SIG, RL, SLOW = ROOT / "data/closure/first_order_source.json", 1 / 6, 0.0636, 2.2477, 30.0
RADII, LAMS = (20, 30, 40, 60, 90), (0.125, 0.25, 0.35)


def resistance(variant):
    """K Lambda of the axis-normal interface from the formula (mean over four lattice offsets) and the computed values."""
    KW, v = cp.VARIANTS[variant], []
    G = KW["g"]
    for sh in (0.0, 0.25, 0.5, 0.75):
        n = 96
        fl = Flat((1, 0), n, 0.25, **KW)
        r, J, e = fl.solve(fl.initial())
        if sh:
            r, J, e = fl.solve(r, J, mass=r.sum() + sh * 2 * (KW["rho_l"] - KW["rho_v"]))
        F, p, h = fl.force(r)[0], psi(r), slice(n // 2, n)
        rl, rv = r[n // 2], r[0]
        cl2 = 1 / 3 + G / 3 * psi(rl) * np.exp(-rl)
        v.append(G * cl2 * np.log(psi(rl) / psi(rv)) / (6 * (F[h] ** 2 / (r[h] * p[h] ** 2)).sum()))
    rows = [json.loads(x) for x in open(ROOT / f"data/closure/orient_{variant}.jsonl")]
    ax = [r["K"] * r["Lambda"] for r in rows if r["normal"] == [1, 0]]
    al = [r["K"] * r["Lambda"] for r in rows]
    return dict(formula=float(np.mean(v)), axis=float(np.mean(ax)), all_min=float(min(al)), all_max=float(max(al)))


def static_amplitude(lam, second):
    """cos 4theta part and mean of rho*(theta) for the source with weight `second` of the second-order moment."""
    out = []
    for t in THETAS:
        Flat.second = 1.0
        fs = cflat.CFlat(t, L=64.0, lam=lam, q=2 * lam / SLOW)
        r, J = fs.initial(), np.zeros((2, fs.n))
        m = r.sum()
        for s in np.linspace(1, second, 1 if second == 1 else 5):  # continuation from the Guo source
            Flat.second = s
            x = cflat.fast_root(fs.residual, np.concatenate([r, J.ravel()]), args=(m,), singular=3).x
            r, J = x[: fs.n], x[fs.n:].reshape(2, fs.n)
        assert np.abs(fs.residual(x, m)).max() < 1e-9
        out.append(r[np.abs(fs.z - fs.L / 2) < 4].mean())
    Flat.second = 1.0
    return float(amp_c(ext_even(THETAS, np.array(out)))), out


def shape(R, rho_star, gam, beta, b, slope4=1.0):
    """a4 of the closed curve of area pi R^2 with Gamma0 kappa(phi) = rho_l0 + beta (a4/R) cos 4theta - rho*(phi), phi the angle of the normal and theta the
    polar angle; beta = 7.5 sigma/c_l^2. b: the part of a4 of order one, as a fourfold part of Gamma, so that a4 = b + slope R to linear order."""
    ph = np.linspace(0, np.pi / 4, 801)
    rs = np.interp(ph, g, ext_even(THETAS, np.array(rho_star)))
    rs = rs.mean() + slope4 * (rs - rs.mean())
    ci = lambda f: np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2) * ph[1]])  # noqa: E731
    a4, th = 0.0, ph.copy()
    for _ in range(80):
        extra = beta * a4 / R * np.cos(4 * th) - rs + b * (15 * gam - beta) / R * np.cos(4 * ph)

        def curve(c):
            rad = gam / (c + extra)  # radius of curvature
            X, Y = ci(-rad * np.sin(ph)), ci(rad * np.cos(ph))
            return Y[-1] - X[-1] + X, Y  # starts on the axis, ends on the diagonal

        def area(c):
            x, y = curve(c)
            r2 = x * x + y * y
            return 2 * np.sum((r2[1:] + r2[:-1]) * np.diff(np.arctan2(y, x))) - np.pi * R * R

        cs = -extra.min() + np.geomspace(1e-6, 1, 80) * 8 * gam / R + 0.02 * gam / R
        v = np.array([area(c) for c in cs])
        i = np.where(v[:-1] * v[1:] < 0)[0][-1]
        x, y = curve(brentq(area, cs[i], cs[i + 1]))
        th, t = np.arctan2(y, x), np.linspace(0, np.pi / 4, 2001)
        r = np.interp(t, th, np.hypot(x, y))
        new = 2 * np.trapezoid(r * np.cos(4 * t), t) / np.trapezoid(r, t)
        if abs(new - a4) < 1e-10:
            break
        a4 = (a4 + new) / 2
    return a4


def flux_profile(lam=0.25, Jn=2e-4, n=96):
    """Axis-normal slab with uniform flux: change of the discrete pressure rho/3 + (G/12) psi_n (psi_{n+1} + psi_{n-1}) and viscous stress 2 Lambda J F/rho."""
    from fan1d import FanSlab
    KW, G = cp.VARIANTS["G-5.5"], -5.5
    out = {}
    for second in (1.0, 0.0):
        fs = FanSlab((1, 0), n, lam, **KW)
        fs.A = 0.0
        r, J = fs.initial(), None
        m = r.sum()
        for s in (1.0,) if second else (1.0, 0.75, 0.5, 0.25, 0.0):
            Flat.second = s
            r, J, e = Flat.solve(fs, r, J, mass=m)
        c1 = fs.interfaces(r)[0]
        fs.pin, fs.Jn = (c1, r[c1]), Jn
        x = least_squares(lambda x: fs.residual_full(x, r.sum()), np.concatenate([r, J.ravel(), [0.0]]), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400).x
        r, J = x[:n], x[n:-1].reshape(fs.d, n)
        F, p = fs.force(r)[0], psi(r)
        P = r / 3 + G / 12 * p * (np.roll(p, -1) + np.roll(p, 1))
        w = slice(fs.interfaces(r)[0] - 9, fs.interfaces(r)[0] + 10)  # evaporating side: liquid to vapor along +n
        v = 2 * lam * J[0] * F / r
        out["guo" if second else "first"] = dict(rho=r[w].tolist(), P=(P[w] - P[w][0]).tolist(), visc=(v[w] if second else 0 * v[w]).tolist(), sum_spread=float(np.ptp(P[w] + second * v[w])))
    Flat.second = 1.0
    print("spread of the sum: %.1e (Guo), %.1e (without the moment); of the pressure alone: %.1e" % (out["guo"]["sum_spread"], out["first"]["sum_spread"], np.ptp(out["guo"]["P"])))
    return out


def drops(d, lam):
    """Runs at tau_+ = 4 (eight initial radii an eighth apart): [R, a4_eq, nu m, rho_l] of every run."""
    sys.path.insert(0, str(ROOT / "analysis"))
    from interface_stress import conditions
    T = []
    for R in RADII:
        v = [conditions(str(f), (6 if R == 90 else 8) * R, taup=4, win=(5, int(0.6 * R)), G=-5.5) for f in sorted(d.glob(f"first4_G-5.5_L{lam}_R{R}_k*.bin"))]
        T.append([[c["R"], c["a4_eq"], (c["m_l"] + c["m_v"]) / 2 * 3.5 / 3, c["rho_l"]] for c in v])
    return T


if __name__ == "__main__":
    old = json.load(open(OUT)) if OUT.exists() else {}
    res = {v: resistance(v) for v in ("G-5.0", "G-5.5", "G-5.8")}
    for v, r in res.items():
        print(v, "K Lambda: formula %.4f, computed %.4f (all orientations and Lambda: %.3f to %.3f)" % (r["formula"], r["axis"], r["all_min"], r["all_max"]))
    prof = flux_profile()
    cl2 = 1 / 3 - 5.5 / 3 * psi(RL) * np.exp(-RL)
    gam = np.mean([np.mean([x["Gamma"] for x in json.load(open(ROOT / f"data/closure/curved_closed_{lam}.json"))["rows"]]) for lam in LAMS])
    slope = lambda r4: -r4 / (15 * gam - 7.5 * SIG / cl2)  # noqa: E731
    lams = LAMS + (1 / 6, 0.18, 0.2)
    with ProcessPoolExecutor() as ex:  # about ten minutes on two cores
        stat = dict(zip(lams, ex.map(static_amplitude, lams, [0.0] * len(lams))))
    r4s, beta = {k: v[0] for k, v in stat.items()}, 7.5 * SIG / cl2
    zero = float(np.exp(np.interp(0, [-r4s[k] for k in sorted(r4s)], [np.log(k) for k in sorted(r4s)])))
    print("Gamma0 %.4f, c_l^2 %.4f; predicted slopes (1e-4):" % (gam, cl2), {round(k, 4): round(slope(v) * 1e4, 2) for k, v in sorted(r4s.items())}, "zero at Lambda = %.3f" % zero)
    small = [shape(R, stat[0.25][1], gam, beta, 0.0, 0.01) for R in (20, 40)]
    print("check of the shape equation at small amplitude: slope / linear slope = %.4f" % ((small[1] - small[0]) / 20 / (0.01 * slope(r4s[0.25]))))
    rows = []
    for lam in LAMS:
        runs = drops(Path(sys.argv[1]), lam) if len(sys.argv) > 1 else [x for x in old["rows"] if x["Lambda"] == lam][0]["runs"]
        M = np.array([np.mean(v, 0) for v in runs])
        se = np.array([np.std(v, axis=0, ddof=1) / np.sqrt(len(v)) for v in runs])
        X = np.vander(M[:, 0], 2) / se[:, 1:2]
        C = np.linalg.inv(X.T @ X)
        b = C @ X.T @ (M[:, 1] / se[:, 1])
        fun = lambda q: (np.array([shape(R, stat[lam][1], gam, beta, q[0]) for R in M[:, 0]]) - M[:, 1]) / se[:, 1]  # noqa: E731
        q = least_squares(fun, [6e-3], diff_step=1e-2)
        lin = M[:, 1] - slope(r4s[lam]) * M[:, 0]
        w = 1 / se[:, 1] ** 2
        chi_lin = float((w * (lin - (w * lin).sum() / w.sum()) ** 2).sum())
        o = dict(Lambda=lam, rho4=r4s[lam], pred=slope(r4s[lam]), slope=float(b[0]), slope_err=float(C[0, 0] ** 0.5), offset=float(b[1]), chi2=float((((M[:, 1] - np.polyval(b, M[:, 0])) / se[:, 1]) ** 2).sum()),
                 b=float(q.x[0]), chi2_shape=float((fun(q.x) ** 2).sum()), chi2_linear_law=chi_lin, rho_star=stat[lam][1], curve=[[R, shape(R, stat[lam][1], gam, beta, q.x[0])] for R in range(5, 96, 5)],
                 spread=float(np.max([np.ptp([x[1] for x in v]) for v in runs]) / 2),
                 identity=(M[:, 1] + M[:, 2] / SIG).tolist(), R=M[:, 0].tolist(), a4=M[:, 1].tolist(), a4_se=se[:, 1].tolist(), runs=runs)
        rows.append(o)
        print(f"Lambda {lam}: rho*_4 {o['rho4']:.3e}; slope of a4 against R (1e-4): predicted {o['pred'] * 1e4:+.2f}, drops {o['slope'] * 1e4:+.2f}({o['slope_err'] * 1e4:.2f}), chi2 {o['chi2']:.1f} for 3; predicted slope and one constant: chi2 {o['chi2_linear_law']:.1f} (linear law), {o['chi2_shape']:.1f} (shape equation) for 4, constant {o['b'] * 1e3:.2f}e-3; half-spread over radii {o['spread']:.1e}")
        print("   a4 (1e-3)", (M[:, 1] * 1e3).round(2), "+-", (se[:, 1] * 1e3).round(2), " a4 + nu m/sigma (1e-3)", (np.array(o["identity"]) * 1e3).round(3))
    json.dump(dict(resistance=res, Gamma0=float(gam), cl2=float(cl2), zero=zero, rho4={str(round(k, 4)): v for k, v in r4s.items()}, profile=prof, rows=rows), open(OUT, "w"), indent=1)
