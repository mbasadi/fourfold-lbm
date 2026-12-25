"""Drops held on a lattice node (solver/sc2d_sym.c): a4 and the Stokes-fit flux of each run without its lattice-offset
term, averages over the lattice offsets, limit of slow flow, fits in 1/R, and comparison with the flat-interface flux.
Fields (scripts/symmetric_jobs.py): [T2_|T4_|off_]G<G>_L<Lambda>_R<R>_k<k>.bin; T2_/T4_: tau+ = 2/4, no prefix: tau+ = 1; off_: tau+ = 2 with
the initial radii shifted by 1/8. Box 8R for R <= 60, 6R for R = 90 and 140. Fluxes are quoted at nu = 1/6 (times nu/(1/6)).

Slow flow: at fixed Lambda only terms of second order in the velocity depend on the viscosity; they scale as 1/(tau+ - 1/2)^2.
Pairs: tau+ = 2 and 4 for G = -5.8 (all R) and for R = 140 (all G); tau+ = 1 and 2 otherwise. "slow" = y(tau2) - [y(tau1) - y(tau2)]/8 or
y(tau2) - (49/40) [y(tau2) - y(tau4)], the difference averaged over the offsets that both runs have.
Errors of the fits: sampling (half the difference between the averages over the two interleaved sets of four offsets, rms per G, for
R <= 40 and, where it was measured and is larger, for R = 60 and 90; radii with two offsets: half the difference between two sets of two), truncation (change of the intercept when R = 20 is left out),
box (0.10e-4, the largest change of the offset mean of a4 between boxes 6R and 8R at R = 60 and 90, for the two radii in boxes 6R). total = root of the sum of squares.
-> data/closure/symmetric_drops.json. Usage: symmetric_drops.py [DIR]; without DIR, refits the stored runs."""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "analysis"), str(ROOT / "theory")]
D = ROOT / "data/closure"
OUT = D / "symmetric_drops.json"
NU = 1 / 6
QK = {-5.5: -0.5078, -5.0: -0.5807, -5.8: -0.4702}  # q K of the axis-normal interface (orient_*.jsonl), the same at every Lambda
SIG = {G: round(json.load(open(D / "virial_tension.json"))[f"G{G}"]["sigma"], 4) for G in QK}
RADII, SMALL = (20, 30, 40, 60, 90, 140), (20, 30, 40, 60)
NAMES = ("B", "m0", "res", "Beq", "resc")  # intercepts of a4, m, a_eq + nu m/sigma, a_eq, a4 + nu m/sigma
BOX_ERR = 0.10e-4  # a4: largest change of the mean of two offsets between boxes 6R and 8R at R = 60 and 90 (scripts/box_viscosity_checks.py)


def parse(path):
    t, G, lam, rt, k = re.match(r"(T[24]_|off_)?G(-?[\d.]+)_L([\d.]+)_R(\d+)_k(\d)", path.stem).groups()
    tp = {None: 1.0, "T2_": 2.0, "T4_": 4.0, "off_": 2.0}[t]
    return tp, float(G), float(lam), int(rt), int(k) + (4 if t == "off_" else 0)


def measure(path):
    from interface_stress import conditions
    tp, G, lam, rt, k = parse(path)
    c = conditions(str(path), (6 if rt >= 90 else 8) * rt, taup=tp, win=(5, int(0.6 * rt)), G=G)
    f = (tp - 0.5) / 3 / NU
    return dict(taup=tp, G=G, Lambda=lam, Rt=rt, k=k, R=c["R"], a4=c["a4"], a4_eq=c["a4_eq"], m_l=c["m_l"] * f, m_v=c["m_v"] * f, V=c["ut_l"] * f)


def closure(G, lam):
    """Predicted flux and its uncertainty: cubic-spline quadrature over fourteen orientations computed at this Lambda
    (scripts/closure2_quadrature.py); uncertainty from the spread of three interpolations and 0.5 % of the tension."""
    x = [r for r in json.load(open(D / "closure2_quadrature.json"))[f"G{G}"] if abs(r["Lambda"] - lam) < 2e-3]
    assert x, f"no flat-interface computation at G {G}, Lambda {lam}"
    v = [x[0]["B"][k] for k in ("linear", "pchip", "spline")]
    return -v[2] * SIG[G] / NU, float(np.hypot(max(v) - min(v), 0.005 * v[2]))


BAND = {G: [complex(*x) for x in json.load(open(D / f"axis_band{t}.json"))["g"]] for G, t in ((-5.5, ""), (-5.0, "_G-5.0"), (-5.8, "_G-5.8"))}


def corrected(r):
    """(R, a4, m, a_eq + nu m/sigma, a_eq, a4 + nu m/sigma) of one run without its lattice-offset term, Eq. (offset); a4: measured
    iso-density contour, a_eq: equimolar surface, from the density moment; node-centred: s0 = R (1 + a4)."""
    G, R = r["G"], r["R"]
    s0 = R * (1 + r["a4"])
    dm = -(8 * QK[G] / (np.pi * np.sqrt(R))) * sum((BAND[G][n] * np.exp(2j * np.pi * n * s0 - 1j * np.pi / 4)).real / np.sqrt(n) for n in range(1, 9))
    a, e, m = r["a4"] + NU * dm / SIG[G], r["a4_eq"] + NU * dm / SIG[G], (r["m_l"] + r["m_v"]) / 2 - dm
    return np.array([R, a, m, e + NU * m / SIG[G], e, a + NU * m / SIG[G]])


def poly(x, y, deg):
    P = np.linalg.pinv(np.vander(x, deg + 1, increasing=True))
    return P @ y, P


if __name__ == "__main__":
    runs = json.load(open(OUT))["runs"] if OUT.exists() else []
    if len(sys.argv) > 1:
        runs = [r for r in runs if "a4_eq" in r]
        have = {(r["taup"], r["G"], r["Lambda"], r["Rt"], r["k"]) for r in runs}
        new = [f for f in sorted(Path(sys.argv[1]).glob("*G*_R*_k*.bin")) if re.match(r"(T[24]_|off_)?G", f.stem) and parse(f) not in have]
        for i, f in enumerate(new):
            runs.append(measure(f))
            if i % 50 == 49:  # keep the measurements if the script is interrupted
                json.dump(dict(runs=runs, fits=[], sampling={}), open(OUT, "w"), indent=1)
                print(f"measured {i + 1} of {len(new)}", flush=True)
    C = {(r["taup"], r["G"], r["Lambda"], r["Rt"], r["k"]): corrected(r) for r in runs}
    get = lambda tp, G, lam, Rt, ks: np.array([C[tp, G, lam, Rt, k] for k in ks if (tp, G, lam, Rt, k) in C])  # noqa: E731
    cases = sorted({(G, lam) for _, G, lam, _, _ in C})

    # sampling error of an average over four (two) offsets: half the difference between interleaved sets, at equal radius
    def half(tp, G, lam, Rt, A, B):
        a, b = get(tp, G, lam, Rt, A), get(tp, G, lam, Rt, B)
        if len(a) < len(A) or len(b) < len(B):
            return None
        near = [t for t in RADII if len(get(tp, G, lam, t, A)) == len(A)]
        mean = np.array([get(tp, G, lam, t, A).mean(0) for t in near])
        i = near.index(Rt)
        j = i + 1 if i + 1 < len(near) else i - 1
        slope = (mean[j] - mean[i]) / (mean[j][0] - mean[i][0])
        d = b.mean(0) - a.mean(0)
        return (d - slope * d[0])[1:] / 2

    samp = {}
    for G in SIG:
        four, large = ([half(2.0, G, lam, t, range(4), range(4, 8)) for g, lam in cases if g == G for t in ts if (2.0, G, lam, t, 7) in C] for ts in ((20, 30, 40), (60, 90)))
        two = [half(2.0, G, lam, t, (0, 2), (1, 3)) for g, lam in cases if g == G for t in (60, 90)]
        f4, f2 = (np.array([v for v in w if v is not None]) for w in (four, two))
        fl = np.array(large)
        s4 = np.sqrt((f4**2).mean(0))
        samp[G] = (s4, np.sqrt((f2**2).mean(0)), np.maximum(s4, np.sqrt((fl**2).mean(0))) if len(fl) else s4)
        print(f"G {G}: sampling error of a4, m4, a_eq + nu m/sigma, a_eq, a4 + nu m/sigma (1e-4): four offsets, R <= 40 {(samp[G][0] * 1e4).round(3)} ({len(f4)} sets), R >= 60 {(samp[G][2] * 1e4).round(3)} ({len(fl)} sets, rms {(np.sqrt((fl**2).mean(0)) * 1e4).round(3) if len(fl) else None}), two offsets {(samp[G][1] * 1e4).round(3)} ({len(f2)})")

    fits = []
    for G, lam in cases:
        s, (m0, dB) = SIG[G], closure(G, lam)
        sets = {}
        for tp in (1.0, 2.0):
            pts = [get(tp, G, lam, t, range(4)) for t in SMALL]
            sets[f"tau{tp:g}"] = np.array([p.mean(0) for p in pts])
        pts, du2, nk = [], [], []
        for t in RADII:
            y2 = get(2.0, G, lam, t, range(4))
            if not len(y2):
                continue
            other, w = (4.0, 49 / 40) if G == -5.8 or t == 140 else (1.0, -1 / 8)
            ks = [k for k in range(4) if (2.0, G, lam, t, k) in C and (other, G, lam, t, k) in C]
            if not ks:
                continue
            d = (get(2.0, G, lam, t, ks) - get(other, G, lam, t, ks)).mean(0) * w
            d[0] = 0
            pts.append(y2.mean(0) - d); du2.append(d * 9); nk.append(len(y2))
        sets["slow"] = np.array(pts)
        for name, T in sets.items():
            R, x = T[:, 0], 1 / T[:, 0]
            o = dict(set=name, G=G, Lambda=lam, sigma=s, m0_pred=m0, B_flux_pred=-NU * m0 / s, dB_flux=dB, R=R.tolist(), a4R=(T[:, 1] * R).tolist(), m=T[:, 2].tolist(), aeqR=(T[:, 4] * R).tolist())
            for j, nm in enumerate(NAMES):
                y = T[:, j + 1]
                o[f"{nm}_lin"], o[f"{nm}_quad"] = float(poly(x[:4], y[:4], 1)[0][0]), float(poly(x[:4], y[:4], 2)[0][0])
                if name == "slow":
                    e = np.array([samp[G][1][j] if n < 4 else samp[G][2][j] if t > 50 else samp[G][0][j] for n, t in zip(nk, R)])
                    o[f"{nm}_se_pts"] = e.tolist()
                    c, P = poly(x, y, 3)
                    o[f"{nm}_cub"], o[f"{nm}_cub_slope"], o[f"{nm}_cub_coef"] = float(c[0]), float(c[1]), c.tolist()
                    o[f"{nm}_cub_resid"] = (y - np.vander(x, 4, increasing=True) @ c).tolist()
                    big = R > 80
                    be = BOX_ERR * (s / NU if nm == "m0" else 1)
                    if len(x) > 5:
                        for n0, tag in ((0, "samp"), (1, "samp_slope")):
                            o[f"{nm}_{tag}"] = float(np.sqrt((P[n0] ** 2 * e**2).sum()))
                        c2, c4 = poly(x[1:], y[1:], 3)[0], poly(x, y, 4)[0]
                        o[f"{nm}_cub30"], o[f"{nm}_quart"], o[f"{nm}_quad30"] = float(c2[0]), float(c4[0]), float(poly(x[1:], y[1:], 2)[0][0])
                        o[f"{nm}_trunc"], o[f"{nm}_trunc_slope"] = float(c2[0] - c[0]), float(c2[1] - c[1])
                        o[f"{nm}_box"] = float(be * abs(P[0][big].sum()))
                        o[f"{nm}_tot"] = float(np.sqrt(o[f"{nm}_samp"] ** 2 + o[f"{nm}_trunc"] ** 2 + o[f"{nm}_box"] ** 2))
                        o[f"{nm}_tot_slope"] = float(np.hypot(np.hypot(o[f"{nm}_samp_slope"], o[f"{nm}_trunc_slope"]), be * abs(P[1][big].sum())))
                        c90 = poly(x[:5], y[:5], 3)[0]
                        o[f"{nm}_cub90"], o[f"{nm}_at140"] = float(c90[0]), [float(y[5]), float(np.polyval(c90[::-1], x[5])), float(np.polyval(poly(x[:4], y[:4], 2)[0][::-1], x[5]))]
            if name == "slow":
                o["u2_at_tau1"] = [d[1:].tolist() for d in du2]
            fits.append(o)
        o = fits[-1]
        f = lambda k: f"{o[k] * 1e4:+.2f}"  # noqa: E731
        print(f"G {G} L {lam:.4f} radii {len(o['R'])} u2 a4 {(np.array(o['u2_at_tau1'])[:, 0] * 1e4).round(2)}")
        if "B_tot" in o:
            for nm, p in (("B", o["B_flux_pred"]), ("m0", m0), ("res", 0.0), ("Beq", o["B_flux_pred"])):
                print(f"   {nm:3s} cub {f(nm + '_cub')} [samp {f(nm + '_samp')} trunc {f(nm + '_trunc')} box {f(nm + '_box')} tot {f(nm + '_tot')}] quart {f(nm + '_quart')} cub90 {f(nm + '_cub90')} quad30 {f(nm + '_quad30')} quad20-60 {f(nm + '_quad')} | pred {p * 1e4:+.2f}({dB * 1e4 * {'B': 1, 'm0': s / NU, 'res': 0, 'Beq': 1}[nm]:.2f}) | y(140) {o[nm + '_at140'][0] * 1e4:.2f} cub90 says {o[nm + '_at140'][1] * 1e4:.2f}, quad {o[nm + '_at140'][2] * 1e4:.2f}")
    json.dump(dict(runs=runs, fits=fits, sampling={str(G): [v.tolist() for v in samp[G]] for G in samp}), open(OUT, "w"), indent=1)
