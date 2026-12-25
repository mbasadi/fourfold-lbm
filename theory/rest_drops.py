"""Shape of drops at rest: schemes that keep a constant discrete chemical potential mu = E0'(rho) - kappa lap(rho) (Lee and Fischer 2006; Guo 2021).

E0 = beta (rho - rho_v)^2 (rho - rho_l)^2, isotropic nine-point Laplacian, kappa = beta D^2 (rho_l - rho_v)^2/8 (profile tanh(2z/D)). A rest state is a stationary
point of a discrete free energy, whatever the relaxation. The ratio D alone fixes the shape: rho = rho_v + (rho_l - rho_v) f reduces mu = const to one
equation with the parameter D. Everything below follows from flat interfaces:
 1. All orientations coexist at mu = 0 (equal-area rule for a symmetric Laplacian): no mismatch, no flux.
 2. The tension sigma(theta) of the discrete free energy has a fourfold part; an equilibrium drop follows it (Wulff), a4 = T4/sigma. Leading order: -4/(315 D^4).
 3. An axis-normal interface at rest at the offset s from the lattice rows needs mu = g(s), periodic in s. On a drop with common mu this adds
    a4 = -(8 drho sqrt(R)/(15 pi sigma)) sum_m Re[g_m exp(2 pi i m s0 - i pi/4)]/sqrt(m),  s0 = R (1 + a4),
    which averages to zero over offsets but grows as sqrt(R); above R_c = (15 sigma/(16 drho |g_1|))^(2/3) several rest states exist.
rest_drops.py            flat interfaces -> data/closure/rest_flat.json
rest_drops.py drops DIR  measure the drops of scripts/rest_jobs.py (solver/rest2d.c) and compare -> data/closure/rest_drops.json"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "theory")]
from o1_outer import amp_c, ext_even, g  # noqa: E402

RL, RV, BETA = 1.0, 0.1, 0.01
DR = RL - RV
E = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)])
W = np.array([1 / 9] * 4 + [1 / 36] * 4)
TH = np.radians([3, 6, 9, 13, 17, 21, 25, 29, 33, 37, 41]) + 0.00123
WIDTHS = (2.5, 2.67, 3.0, 4.0, 5.0)
kappa = lambda D: BETA * D * D * DR**2 / 8  # noqa: E731
sigma0 = lambda D: DR**3 / 6 * np.sqrt(2 * kappa(D) * BETA)  # continuum  # noqa: E731
E0 = lambda r: BETA * (r - RV) ** 2 * (r - RL) ** 2  # noqa: E731
m0 = lambda r: 2 * BETA * (r - RV) * (r - RL) * (2 * r - RL - RV)  # noqa: E731
dm = lambda r: 2 * BETA * ((r - RL) * (2 * r - RL - RV) + (r - RV) * (2 * r - RL - RV) + 2 * (r - RV) * (r - RL))  # noqa: E731


def tension(th, D):
    """excess free energy per length of a flat interface at rest at mu = 0, normal at the angle th (continuous-shift form, spectral grid)"""
    h = D / 12
    n = int(round(14 * D / h))
    z, k = np.arange(n) * h, 2 * np.pi * np.fft.fftfreq(n, h)
    sym = sum(6 * w * (np.cos(k * c) - 1) for w, c in zip(W, E @ np.array([np.cos(th), np.sin(th)])))
    lap = lambda r: np.fft.ifft(np.fft.fft(r) * sym).real  # noqa: E731
    Lm = np.fft.ifft(np.fft.fft(np.eye(n), axis=0) * sym[:, None], axis=0).real
    s = lambda c: np.tanh(2 * (z - c) / D)  # noqa: E731
    r = (RL + RV) / 2 + DR / 2 * (s(n * h / 4) - s(3 * n * h / 4) - 1)
    for _ in range(30):
        f = m0(r) - kappa(D) * lap(r)
        if np.abs(f).max() < 1e-16:
            break
        r = r + np.linalg.lstsq(np.diag(dm(r)) - kappa(D) * Lm, -f, rcond=1e-9)[0]  # minimum norm: both interfaces can be shifted freely
    return float(h * np.sum(E0(r) - kappa(D) / 2 * r * lap(r)) / 2), float(np.abs(f).max())


def band(D, n=64, steps=64):
    """mu = g(s) of the axis-normal rest states at the offset s; Fourier coefficients g_m, m = 1-4"""
    x, i = np.arange(n) - n // 2, np.arange(n)
    L = np.zeros((n, n))
    L[i, i], L[i, (i + 1) % n], L[i, (i - 1) % n] = -2, 1, 1
    r, mu, S, G, err = (RL + RV) / 2 - DR / 2 * np.tanh(2 * (np.abs(x) - n / 4) / D), 0.0, [], [], 0.0
    for q in range(steps):
        M = n * RV + 2 * DR * (n / 4 + q / steps)
        if q:
            d = np.abs(np.gradient(r))
            r = r + 2 * DR / steps * d / d.sum()
        for _ in range(40):
            f = np.append(m0(r) - kappa(D) * L @ r - mu, r.sum() - M)
            if np.abs(f).max() < 1e-15 * n:
                break
            J = np.zeros((n + 1, n + 1))
            J[:n, :n], J[:n, n], J[n, :n] = np.diag(dm(r)) - kappa(D) * L, -1, 1
            y = np.linalg.solve(J, -f)
            r, mu = r + y[:n], mu + y[n]
        err = max(err, np.abs(f).max())
        S.append((r.sum() - n * r[0]) / (r[n // 2] - r[0]) / 2)
        G.append(mu)
    S = np.array(S)
    A = np.column_stack([np.ones(steps)] + [f(2 * np.pi * m * S) for m in range(1, 5) for f in (np.cos, np.sin)])
    c = np.linalg.lstsq(A, np.array(G), rcond=None)[0]
    return [complex(c[2 * m - 1], -c[2 * m]) / 2 for m in range(1, 5)], float(np.abs(A @ c - G).max()), err


def flat():
    out = {}
    for D in WIDTHS:
        v = [tension(t, D) for t in TH]
        e = ext_even(TH, np.array([x[0] for x in v]))
        sig = float(np.trapezoid(e, g) / (np.pi / 4))
        gm, fit, err = band(D)
        out[f"{D:g}"] = dict(sigma=sig, sigma_ratio=sig / sigma0(D), T4_over_sigma=float(amp_c(e) / sig), T8_over_sigma=float(2 * np.trapezoid(e * np.cos(8 * g), g) / (np.pi / 4) / sig), leading=-4 / 315 / D**4,
                             g=[[x.real, x.imag] for x in gm], R_c=float((15 * sig / (16 * DR * abs(gm[0]))) ** (2 / 3)), err=max([x[1] for x in v] + [err]))
        o = out[f"{D:g}"]
        print(f"D {D}: sigma/continuum {o['sigma_ratio']:.5f}, T4/sigma {o['T4_over_sigma'] * 1e4:.3f}e-4 (leading order {o['leading'] * 1e4:.3f}e-4), T8/sigma {o['T8_over_sigma']:.1e}, |g_1| {abs(gm[0]):.2e}, R_c {o['R_c']:.0f}, err {o['err']:.0e}")
    json.dump(out, open(ROOT / "data/closure/rest_flat.json", "w"), indent=1)


def predict(F, R, a4):
    s0 = R * (1 + a4)
    return F["T4_over_sigma"] - 8 * DR * np.sqrt(R) / (15 * np.pi * F["sigma"]) * sum((complex(*x) * np.exp(2j * np.pi * m * s0 - 1j * np.pi / 4)).real / np.sqrt(m) for m, x in enumerate(F["g"], 1))


def measure(f):
    from an import load
    from drop_diagnostics import analyse
    n, D, tp, R, k = re.match(r"(rest|s\d)_D([\d.]+?)(?:_t([\d.]+))?_R(\d+)_k(\d)", f.stem).groups()
    L = round((f.stat().st_size / 40) ** 0.5)
    m, _ = analyse(str(f), L)
    a = load(str(f), L)
    return dict(scheme="Lee-Fischer" if n in ("rest", "s2") else "Guo", D=D, taup=float(tp or 1.0), Rt=int(R), k=int(k), R=m["Req"], a4=m["a4_eq"], u_max=float(np.hypot(a[1], a[2]).max()))


def drops(d):
    F = json.load(open(ROOT / "data/closure/rest_flat.json"))
    fs = sorted([f for f in Path(d).glob("*_k?.bin") if re.match(r"(rest|s\d)_D", f.stem)])
    with ProcessPoolExecutor(2) as ex:
        runs = list(ex.map(measure, fs))
    for r in runs:
        r["pred"] = float(predict(F[r["D"]], r["R"], r["a4"]))
    rows = []
    for key in sorted({(r["scheme"], r["D"], r["taup"], r["Rt"]) for r in runs}):
        v = sorted([r for r in runs if (r["scheme"], r["D"], r["taup"], r["Rt"]) == key], key=lambda r: r["k"])
        a, p = np.array([r["a4"] for r in v]), np.array([r["pred"] for r in v])
        T = F[key[1]]["T4_over_sigma"]
        o = dict(scheme=key[0], D=key[1], taup=key[2], Rt=key[3], n=len(v), mean=float(a.mean()), se=float(abs(a[:4].mean() - a[4:].mean()) / 2) if len(v) == 8 else None, T4=T, mean_pred=float(p.mean()), spread=float(a.std()), spread_pred=float(p.std()), corr=float(np.corrcoef(a, p)[0, 1]), slope=float(np.polyfit(p, a, 1)[0]), u_max=max(r["u_max"] for r in v))
        rows.append(o)
        print(f"{key[0]:11s} D {key[1]:4s} tau+ {key[2]:.2f} R {key[3]:3d} n {len(v)}: mean a4 {o['mean'] * 1e4:+7.3f}e-4 ({(o['se'] or np.nan) * 1e4:.3f}), T4/sigma {T * 1e4:+.3f}e-4, predicted at the offsets reached {o['mean_pred'] * 1e4:+.3f}e-4; spread {o['spread'] * 1e4:.2f}e-4, predicted {o['spread_pred'] * 1e4:.2f}e-4, slope {o['slope']:.2f} corr {o['corr']:.3f}; u_max {o['u_max']:.0e}")
    json.dump(dict(runs=runs, rows=rows), open(ROOT / "data/closure/rest_drops.json", "w"), indent=1)


if __name__ == "__main__":
    drops(sys.argv[2]) if sys.argv[1:2] == ["drops"] else flat()
