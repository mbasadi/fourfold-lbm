"""Where the size-independent anisotropy vanishes, from the equation of state alone, against the exact flat steady states.

Leading order in gradients (manuscript Sec. "What sets the zero"): the force that holds a density at rest has the anisotropic part
(Lambda - 1/10)/144 rho^(5) cos 4theta along the normal, and the interaction force has a G/1440 psi psi^(5) cos 4theta, where a = 1 for the
lattice weights and 0 for stencils isotropic to sixth order. The solvability condition of the interface with the weight psi'/psi^(1 + eps),
eps = (6 e4 - 2)/(6 e4 + 1), gives
    rho*_4 = C (Lambda - Lambda*),   C = int rho^(4) w dn / (144 c_l^2 int w dn),   Lambda* = 1/10 + a (G/10) int X w dn / int rho^(4) w dn,
    X = psi psi'''' - psi' psi''' + psi''^2/2,
    K Lambda = -c_l^2 int w dn / (2 int (G/3) psi psi'/rho w dn) (outward normal),   B = K Lambda rho*_4 / (3 sigma).
With s = psi as the variable, (psi')^2 = Q(s) is an explicit integral of the equation of state and no profile is needed.

zero_formula.py formula            table of the formula
zero_formula.py full [names]       exact flat states of ten orientations for the cases below -> data/closure/zero_formula.json
zero_formula.py flux               rho*, K, and B of the stencils of Lulli et al. (2021) -> data/closure/stencil_flux.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

import cflat
from flat1d import force_stencil
from o1_outer import amp_c, ext_even, g

ROOT = Path(__file__).resolve().parents[1]
TH = np.radians([5, 9, 13, 17, 21, 25, 29, 33, 37, 41]) + 0.00123
LAMS = (0.05, 0.1, 0.125, 0.1667, 0.25, 0.35, 0.5)
# name: stencil, G, e4, a, densities to start from, period, grid spacing, width to start from
CASES = {
    "G-4.2": ("0", -4.2, 1 / 3, 1, 1.146, 0.369, 256, 0.5, 9.0), "G-4.4": ("0", -4.4, 1 / 3, 1, 1.373, 0.268, 192, 0.5, 6.5),
    "G-4.6": ("0", -4.6, 1 / 3, 1, 1.562, 0.203, 160, 0.5, 5.0), "G-4.8": ("0", -4.8, 1 / 3, 1, 1.731, 0.156, 128, 0.5, 4.0),
    "G-5.0": ("0", -5.0, 1 / 3, 1, 1.888, 0.119, 96, 0.25, 3.3), "G-5.25": ("0", -5.25, 1 / 3, 1, 2.073, 0.084, 96, 0.25, 3.0),
    "G-5.5": ("0", -5.5, 1 / 3, 1, 2.247, 0.0558, 96, 0.25, 2.85), "G-5.8": ("0", -5.8, 1 / 3, 1, 2.449, 0.0315, 96, 0.25, 2.6),
    "8_G-4.2": ("8", -4.2, 4 / 7, 0, 1.146, 0.369, 320, 0.5, 11.0), "6_G-4.2": ("6", -4.2, 2 / 5, 0, 1.146, 0.369, 288, 0.5, 9.5),
    "8_G-4.4": ("8", -4.4, 4 / 7, 0, 1.373, 0.268, 192, 0.5, 7.5), "8_G-4.8": ("8", -4.8, 4 / 7, 0, 1.731, 0.156, 160, 0.5, 5.0), "8": ("8", -5.5, 4 / 7, 0, 2.27, 0.073, 96, 0.25, 3.5),
    "6_G-4.4": ("6", -4.4, 2 / 5, 0, 1.373, 0.268, 192, 0.5, 7.0), "6_G-4.8": ("6", -4.8, 2 / 5, 0, 1.731, 0.156, 128, 0.5, 4.5), "6": ("6", -5.5, 2 / 5, 0, 2.25, 0.0625, 96, 0.25, 3.0),
    "6p": ("6p", -5.5, 2 / 5, 0, 2.25, 0.0625, 96, 0.25, 3.0), "8p": ("8p", -5.5, 4 / 7, 0, 2.27, 0.073, 96, 0.25, 3.5),
    "e0.8": ("e0.8", -5.5, 0.8, 0, 2.2816, 0.0813, 128, 0.5, 4.5), "e1.2": ("e1.2", -5.5, 1.2, 0, 2.29, 0.0893, 160, 0.5, 6.0), "e1.8": ("e1.8", -5.5, 1.8, 0, 2.297, 0.0947, 192, 0.5, 8.0),
}
s, Q, G, P, e, b = sp.symbols("s Q G P e b")
_rho = -sp.log(1 - s)
_dQ = e * Q / s + 72 / (G * b) * (P - _rho / 3 - G * s**2 / 6) / s
_D = lambda u: sp.diff(u, s) + sp.diff(u, Q) * _dQ  # noqa: E731
_A = lambda u: Q * _D(_D(u)) + _dQ / 2 * _D(u)  # second derivative along the normal  # noqa: E731
_X = s * _A(_A(s)) - Q * _D(_dQ) / 2 + (_dQ / 2) ** 2 / 2
_f4, _fX = (sp.lambdify((s, Q, G, P, e, b), u * s ** (-1 - e), "numpy") for u in (_A(_A(_rho)), _X))


def coexistence(G, eps):
    """pressure and psi of vapor and liquid from the mechanical equilibrium of a flat interface"""
    p, dp = lambda x: -np.log1p(-x) / 3 + G * x * x / 6, lambda x: 1 / (3 * (1 - x)) + G * x / 3
    x = np.linspace(1e-6, 1 - 1e-6, 200001)
    z = x[:-1][np.diff(np.sign(dp(x))) != 0]  # spinodals
    lim = lambda P: (brentq(lambda x: p(x) - P, 1e-14, z[0], xtol=1e-16), brentq(lambda x: p(x) - P, z[1], 1 - 1e-12, xtol=1e-16))  # noqa: E731
    area = lambda P: quad(lambda x: (P - p(x)) * x ** (-1 - eps), *lim(P), epsabs=1e-14, epsrel=1e-12, limit=400)[0]  # noqa: E731
    P0 = brentq(area, max(p(z[1]), 1e-9) + 1e-9, p(z[0]) - 1e-9, xtol=1e-16)
    return (P0,) + lim(P0)


def formula(G, e4=1 / 3, a=1.0, n=400):
    eps, be = (6 * e4 - 2) / (6 * e4 + 1), 1 + 6 * e4
    P0, sv, sl = coexistence(G, eps)
    x, W = np.polynomial.legendre.leggauss(n)
    x, W = 0.5 * (sl + sv) + 0.5 * (sl - sv) * x, W * 0.5 * (sl - sv)
    f = lambda t: (P0 + np.log1p(-t) / 3 - G * t * t / 6) * t ** (-1 - eps)  # noqa: E731
    I = [quad(f, sv, y, epsabs=1e-15, epsrel=1e-11)[0] if y < (sl + sv) / 2 else -quad(f, y, sl, epsabs=1e-15, epsrel=1e-11)[0] for y in x]
    q = 72 / (G * be) * x**eps * np.array(I)  # (psi')^2
    N, I4, IX = (x ** (-1 - eps) * W).sum(), (_f4(x, q, G, P0, eps, be) * W).sum(), (_fX(x, q, G, P0, eps, be) * W).sum()
    r, cl2 = -np.log1p(-x), 1 / 3 + G / 3 * sl * (1 - sl)
    KL = cl2 * N / (2 * (G / 3 * x * np.sqrt(q) / r * x ** (-1 - eps) * W).sum())
    sig, C = -G * e4 / 6 * (np.sqrt(q) * W).sum(), I4 / N / 144 / cl2
    rl, rv = -np.log1p(-sl), -np.log1p(-sv)
    return dict(G=G, e4=e4, a=a, rho_l=rl, rho_v=rv, width=(rl - rv) / (np.sqrt(q) / (1 - x)).max(), C=C, zero=0.1 + a * G / 10 * IX / I4, K_Lambda=KL, sigma=sig, dB_dLambda=KL * C / (3 * sig))


def full(name):
    """fourfold part of the static liquid density from the exact equations, slow flow, continuous in Lambda"""
    st, G_, e4, a, rl, rv, L, h, wd = CASES[name]
    R, err = np.zeros((len(LAMS), len(TH))), 0
    for j, th in enumerate(TH):
        x = None
        for i, lam in enumerate(LAMS):
            fs = cflat.CFanSlab(th, L=L, h=h, lam=lam, q=2 * lam / 30, g=G_, rho_l=rl, rho_v=rv, stencil=st)
            if x is None:
                r = fs.initial(width=wd)
                x, m = np.concatenate([r, np.zeros(2 * fs.n)]), r.sum()
            x = cflat.fast_root(fs.residual, x, args=(m,), singular=3).x
            err = max(err, np.abs(fs.residual(x, m)).max())
            r = x[: fs.n]
            R[i, j] = fs.plateau(r, x[fs.n:].reshape(2, fs.n), fs.right_interface(r) * h, -1, (0.12 * L, 0.2 * L))[0]
    A = np.array([amp_c(ext_even(TH, v)) for v in R])
    i, t, zero = np.where(np.diff(np.sign(A)))[0], np.log(LAMS), None
    if len(i):  # cubic through the four values around the sign change
        k = slice(max(0, i[0] - 1), max(0, i[0] - 1) + 4)
        zero = float(np.exp(np.polyfit(A[k], t[k], 3)[-1]))
    f = formula(G_, e4, a)
    o = dict(name=name, stencil=st, G=G_, e4=e4, Lambda=list(LAMS), rho4=A.tolist(), zero=zero, formula=f, err=float(err), rho_star=R.tolist())
    dz = f"zero {zero:.4f}, (zero - formula) width^2 = {(zero - f['zero']) * f['width'] ** 2:+.2f}" if zero else "no zero in the range"
    print(f"{name:8s} width {f['width']:.2f} err {err:.0e} {dz}, formula {f['zero']:.4f}; rho*_4 (1e-4)", (A * 1e4).round(2), "formula", (f["C"] * (np.array(LAMS) - f["zero"]) * 1e4).round(2), flush=True)
    return o


def flux(a):
    """B from flat interfaces that carry a flux, as in theory/closure_cont.py"""
    st, lam = a
    from tension_stencil import sigma

    v = CASES[st]
    cflat.CFanSlab = partial(FAN, g=v[1], rho_l=v[4], rho_v=v[5])
    kd = [cflat.kinetic(t, lam, q=2 * lam / 30, Jn=2e-4, stencil=st) for t in TH]
    K, r = ext_even(TH, np.array([o["K"] for o in kd])), ext_even(TH, np.array([o["rho_star"] for o in kd]))
    m4 = float(2 * lam * amp_c(K * (np.trapezoid(K * r, g) / np.trapezoid(K, g) - r)))
    kw = dict(g=v[1], rho_l=v[4], rho_v=v[5])
    sig = np.mean([sigma(n, 0.25, kw, force_stencil(st), positions=8) for n in ((1, 0), (1, 1))])
    o = dict(stencil=st, Lambda=lam, m4=m4, sigma=float(sig), B=float(-m4 / 6 / sig), K_Lambda=float(np.mean(K) * lam), rho4=float(amp_c(r)), err=max(x["err"] for x in kd), rho_star=[x["rho_star"] for x in kd], K=[x["K"] for x in kd])
    print(f"{st:3s} Lambda {lam}: rho*_4 {o['rho4'] * 1e4:+.2f}e-4, K Lambda {o['K_Lambda']:.4f}, sigma {sig:.5f}, m4 {m4 * 1e4:+.2f}e-4, B {o['B'] * 1e4:+.2f}e-4 (err {o['err']:.0e})", flush=True)
    return o


FAN = cflat.CFanSlab
if __name__ == "__main__":
    if sys.argv[1] == "formula":
        for n, c in CASES.items():
            f = formula(c[1], c[2], c[3])
            print(f"{n:8s}", {k: round(v, 5) for k, v in f.items()})
    elif sys.argv[1] == "full":
        F = ROOT / "data/closure/zero_formula.json"
        res = json.load(open(F)) if F.exists() else {}
        with ProcessPoolExecutor(2) as ex:
            for o in ex.map(full, sys.argv[2:] or list(CASES)):
                res[o["name"]] = o
                json.dump(res, open(F, "w"), indent=1)
    else:
        with ProcessPoolExecutor(2) as ex:
            res = list(ex.map(flux, [(st, lam) for lam in (0.125, 0.25) for st in ("6", "6p", "8", "8p")]))
        json.dump(res, open(ROOT / "data/closure/stencil_flux.json", "w"), indent=1)
