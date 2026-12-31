"""Effect of the lattice-offset correction, Eq. (offset), on the large drops of Table II: B from the fits of third degree with and without it, the change of
the averages of a4, the offsets of the steady radii, and the regression of the deviations of a4 from the average of each case on the equation (App. G 5, SM Sec. S8).
offset_correction.py -> data/closure/offset_correction.json"""
import json
from pathlib import Path

import numpy as np

import symmetric_drops as sd

RADII = (20, 30, 40, 60, 90, 140)
runs = {(r["taup"], r["G"], r["Lambda"], r["Rt"], r["k"]): r for r in json.load(open(sd.OUT))["runs"]}


def value(key, on):
    r = runs[key]
    return np.array([r["R"], sd.corrected(r)[1] if on else r["a4"], sd.corrected(r)[4] if on else r["a4_eq"]])


def slow(G, lam, t, on):
    """average over the initial radii in the limit of slow flow, as in symmetric_drops.py"""
    ks = [k for k in range(4) if (2.0, G, lam, t, k) in runs]
    other, w = (4.0, 49 / 40) if G == -5.8 or t == 140 else (1.0, -1 / 8)
    both = [k for k in ks if (other, G, lam, t, k) in runs]
    d = np.mean([value((2.0, G, lam, t, k), on) - value((other, G, lam, t, k), on) for k in both], 0) * w
    d[0] = 0
    return np.mean([value((2.0, G, lam, t, k), on) for k in ks], 0) - d


out = []
for G, lam in sorted({(k[1], k[2]) for k in runs}):
    y = {on: np.array([slow(G, lam, t, on) for t in RADII]) for on in (True, False)}
    B = {on: float(sd.poly(1 / v[:, 0], v[:, 1], 3)[0][0]) for on, v in y.items()}
    gap = []
    for t in RADII:
        z = np.sort([runs[k]["R"] * (1 + runs[k]["a4"]) % 1 for k in [(2.0, G, lam, t, j) for j in range(4)] if k in runs])
        gap.append(float(np.max(np.diff(np.append(z, z[0] + 1)))))
    out.append(dict(G=G, Lambda=lam, B=B[True], B_uncorrected=B[False], B_flux=-sd.NU * sd.closure(G, lam)[0] / sd.SIG[G], change_a4=(y[False][:, 1] - y[True][:, 1]).tolist(), gap=gap))
    print(f"G {G} Lambda {lam:.4f}: B {B[True] * 1e4:+.2f}, without correction {B[False] * 1e4:+.2f}, B_flux {out[-1]['B_flux'] * 1e4:+.2f}; change of the averages of a4 {(np.array(out[-1]['change_a4']) * 1e4).round(2)}; largest gap of the offsets {np.round(gap, 2)}")
reg = {}
for G in sd.SIG:
    for name, rs in (("20-40", (20, 30, 40)), ("60-140", (60, 90, 140))):
        X, Y = [], []
        for tp, lam, t in sorted({(k[0], k[2], k[3]) for k in runs if k[1] == G and k[3] in rs and k[0] >= 2}):
            ks = [k for k in range(8) if (tp, G, lam, t, k) in runs]
            if len(ks) >= 4:
                off, on = (np.array([value((tp, G, lam, t, k), f)[1] for k in ks]) for f in (False, True))
                X += list((off - on) - (off - on).mean()); Y += list(off - off.mean())
        X, Y = np.array(X), np.array(Y)
        reg[f"{G} {name}"] = dict(n=len(X), slope=float(X @ Y / (X @ X)), correlation=float(np.corrcoef(X, Y)[0, 1]), scatter=float(Y.std()), left=float((Y - X).std()))
        print(G, "R", name, {k: round(v, 6) for k, v in reg[f"{G} {name}"].items()})
r = {t: [runs[2.0, -5.8, 0.25, t, k]["R"] % 1 for k in range(4)] for t in RADII}
print("G -5.8, Lambda 1/4, fractional parts of the steady radii:", {t: np.round(np.sort(v), 2) for t, v in r.items()})
json.dump(dict(cases=out, regression=reg), open(sd.ROOT / "data/closure/offset_correction.json", "w"), indent=1)
