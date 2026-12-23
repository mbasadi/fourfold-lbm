"""Drops held on a lattice node (solver/sc2d_sym.c), so that four initial radii a quarter apart sample the lattice
offsets uniformly: a4 and the Stokes-fit flux of each run without its lattice-offset term, averages with standard
errors, fits in 1/R, comparison with the flat-interface flux prediction. The set "slow" removes the terms of second
order in the velocity with the two viscosities, y = y(tau2) - [y(tau1) - y(tau2)]/8. Usage: symmetric_drops.py DIR  (fields <DIR>/G<G>_L<Lambda>_R<R>_k<k>.bin, box 8R)
Files T2_G... are the same drops at tau+ = 2 (three times the viscosity at the same Lambda); their fluxes are quoted
times nu/(1/6), the value they would have at tau+ = 1 without inertia.
-> data/closure/symmetric_drops.json (per run and per Lambda). Without DIR, refits the stored runs."""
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
SIG = {-5.0: 0.0334 / 0.9277, -5.5: 0.0636, -5.8: 0.076 / 0.9277}  # asymptotic (virial) tension, as closure2_quadrature.py


def parse(path):
    t, G, lam, rt, k = re.match(r"(T2_)?G(-?[\d.]+)_L([\d.]+)_R(\d+)_k(\d)", path.stem).groups()
    return 2.0 if t else 1.0, float(G), float(lam), int(rt), int(k)


def measure(path):
    from interface_stress import conditions
    tp, G, lam, rt, k = parse(path)
    c = conditions(str(path), 8 * int(rt), taup=tp, win=(5, int(0.6 * int(rt))), G=float(G))
    f = (tp - 0.5) / 3 / NU
    c["m_l"], c["m_v"] = c["m_l"] * f, c["m_v"] * f
    return dict(taup=tp, G=float(G), Lambda=float(lam), Rt=int(rt), k=int(k), R=c["R"], a4=c["a4"], m_l=c["m_l"], m_v=c["m_v"])


def closure(G, lam):
    rows = json.load(open(D / f"closure2_G{G}.json"))
    x = min(rows, key=lambda r: abs(r["Lambda"] - lam))
    if abs(x["Lambda"] - lam) < 2e-3:
        return 2 * lam * x["J4"]
    L = np.array([r["Lambda"] for r in rows]); m = np.array([2 * r["Lambda"] * r["J4"] for r in rows])
    return float(np.interp(lam, L, m))


if __name__ == "__main__":
    runs = json.load(open(OUT))["runs"] if OUT.exists() else []
    if len(sys.argv) > 1:
        have = {(r["taup"], r["G"], r["Lambda"], r["Rt"], r["k"]) for r in runs}
        for f in sorted(Path(sys.argv[1]).glob("*G*_R*_k*.bin")):
            if "map" not in f.stem and parse(f) not in have:
                runs.append(measure(f))
    # lattice-offset term of Eq. (offset), node-centred drop: s0 = frac(R(1 + a4)) on all four axes
    band = {G: [complex(*x) for x in json.load(open(D / f"axis_band{t}.json"))["g"]] for G, t in ((-5.5, ""), (-5.0, "_G-5.0"), (-5.8, "_G-5.8"))}

    def corrected(r):
        """a4 and (m_l + m_v)/2 of one run without its lattice-offset term."""
        s0, R = r["R"] * (1 + r["a4"]) % 1, r["R"]
        dm = -(8 * QK[r["G"]] / (np.pi * np.sqrt(R))) * sum((band[r["G"]][n] * np.exp(2j * np.pi * n * s0 - 1j * np.pi / 4)).real / np.sqrt(n) for n in range(1, 9))
        return r["a4"] + NU * dm / SIG[r["G"]], (r["m_l"] + r["m_v"]) / 2 - dm

    def fit(x, y, e, deg):
        P = np.linalg.pinv(np.vander(x, deg + 1, increasing=True))
        return float((P @ y)[0]), float(np.sqrt((P[0] ** 2 * e**2).sum()))

    fits, table = [], {}
    for tp, G, lam in sorted({(r["taup"], r["G"], r["Lambda"]) for r in runs}):
        rr = [r for r in runs if (r["taup"], r["G"], r["Lambda"]) == (tp, G, lam)]
        Rts = [t for t in (20, 30, 40, 60) if sum(r["Rt"] == t for r in rr) == 4]
        if len(Rts) < 4:
            continue
        cor = np.array([[corrected(r) for r in sorted(rr, key=lambda r: r["k"]) if r["Rt"] == t] for t in Rts])  # radius, k, (a4, m)
        R = np.array([np.mean([r["R"] for r in rr if r["Rt"] == t]) for t in Rts])
        raw = np.array([[r["a4"] for r in sorted(rr, key=lambda r: r["k"]) if r["Rt"] == t] for t in Rts])
        table[tp, G, lam] = (R, cor[..., 0], cor[..., 1], raw)
    keys = sorted({(G, lam) for _, G, lam in table})
    for G, lam in keys:
        s, m0 = SIG[G], closure(G, lam)
        sets = {f"tau{tp:g}": table[tp, G, lam] for tp in (1.0, 2.0) if (tp, G, lam) in table}
        if len(sets) == 2:  # at fixed Lambda only O(u^2) terms depend on the viscosity; they are 9 times weaker at tau+ = 2
            t1, t2 = sets["tau1"], sets["tau2"]
            sets["slow"] = ((t1[0] + t2[0]) / 2, *(t2[j] - (t1[j] - t2[j]) / 8 for j in (1, 2, 3)))
        for name, (R, a, m, raw) in sets.items():
            x, n = 1 / R, a.shape[1]
            o = dict(set=name, G=G, Lambda=lam, sigma=s, m0_pred=m0, B_flux_pred=-NU * m0 / s, R=R.tolist(), a4R=(a.mean(1) * R).tolist(),
                     m=m.mean(1).tolist(), sd_raw=(raw.std(1) * R).tolist(), sd_corr=(a.std(1) * R).tolist())
            for nm, y in (("B", a), ("m0", m), ("res", a + NU * m / s)):
                e = y.std(1, ddof=1) / np.sqrt(n)
                o[f"{nm}_lin"], o[f"{nm}_lin_se"] = fit(x, y.mean(1), e, 1)
                o[f"{nm}_quad"], o[f"{nm}_quad_se"] = fit(x, y.mean(1), e, 2)
                o[f"{nm}_quad_no_R20"] = float(np.polyfit(x[1:], y.mean(1)[1:], 2)[-1])
                o[f"{nm}_R32"] = float(np.linalg.lstsq(np.column_stack([np.ones(4), x, x**1.5]), y.mean(1), rcond=None)[0][0])
                o[f"{nm}_R3"] = float(np.linalg.lstsq(np.column_stack([np.ones(4), x, x**3]), y.mean(1), rcond=None)[0][0])
            fits.append(o)
            v = lambda k: f"{o[k]*1e4:+6.2f}({o[k+'_se']*1e4:.2f})"  # noqa: E731
            print(f"G {G} L {lam:.4f} {name:5s} B lin {v('B_lin')} quad {v('B_quad')} [noR20 {o['B_quad_no_R20']*1e4:+.1f}; 3/2 {o['B_R32']*1e4:+.1f}, 3 {o['B_R3']*1e4:+.1f}] flux {o['B_flux_pred']*1e4:+.1f}"
                  f" | m4 quad {v('m0_quad')} pred {m0*1e4:+.2f} | delta {v('res_quad')} | sd a4R {np.mean(o['sd_raw']):.4f}->{np.mean(o['sd_corr']):.4f}")
        if "slow" in sets:
            print("      O(u^2) part at tau+ = 1, a4:", ((sets["tau1"][1] - sets["slow"][1]).mean(1) * 1e4).round(2), " a4 + nu m/s:",
                  ((sets["tau1"][1] - sets["slow"][1] + NU * (sets["tau1"][2] - sets["slow"][2]) / s).mean(1) * 1e4).round(2))
    zeros = {}
    for G in sorted({f["G"] for f in fits}):
        for name in ("tau1", "tau2", "slow"):
            F = [f for f in fits if (f["G"], f["set"]) == (G, name)]
            L = np.array([f["Lambda"] for f in F])
            for k in ("B_lin", "B_quad", "B_R32", "B_R3", "B_flux_pred", "m0_quad", "m0_pred"):
                y = np.array([f[k] for f in F])
                i = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]
                if len(i):
                    i = i[0]
                    zeros.setdefault(f"G{G}", {}).setdefault(name, {})[k] = float(L[i] - y[i] * (L[i + 1] - L[i]) / (y[i + 1] - y[i]))
        for name, z in zeros.get(f"G{G}", {}).items():
            print(f"zeros G {G} {name}:", {k: round(v, 4) for k, v in z.items()})
    json.dump(dict(runs=runs, fits=fits, zeros=zeros), open(OUT, "w"), indent=1)
