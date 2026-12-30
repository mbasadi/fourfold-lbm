"""Large spheres (scripts/sphere_jobs.py) against data/closure/sphere_predictions.json. Written before any of the spheres was measured.
sphere_test.py DIR   measure DIR/*.bin -> data/closure/large_spheres.json
sphere_test.py       report
sphere_test.py table rows of the table in the Supplemental Material (added after the comparison)

Comparison: mean of c4 over the four initial radii (contour at the equimolar radius, 4000 rays) against the prediction at the mean measured radius (parabola in R through
the three stored values next to it) plus the stored estimate for the box. Error of a mean: half the difference between the two interleaved pairs of radii, as for the
smaller spheres. Zero of c4: parabola in Lambda through the three means, as in the predictions."""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data/closure"
sys.path.insert(0, str(ROOT / "analysis"))


def measure(d):
    import an3d_sym as a

    out = []
    for f in sorted(Path(d).glob("L*_R*_k*.bin")):
        if not Path(str(f) + ".done").exists():
            continue
        lam, R, k = re.match(r"L([\d.]+)_R(\d+)_k(\d)", f.name).groups()
        q = a.load(f)
        steps, change = re.search(r"stop t (\d+) change (\S+)", open(str(f) + ".log").read()).groups()
        out.append(dict(Lambda=float(lam), Rt=int(R), k=int(k), taup=2.0, **a.measure(q[0], 4000), umax=float(np.sqrt((q[1:] ** 2).sum(0)).max()), steps=int(steps), change=float(change)))
        print(f.name, f"Req {out[-1]['Req']:.4f} c4 {out[-1]['c4'] * 1e4:+.3f}e-4", flush=True)
    json.dump(out, open(C / "large_spheres.json", "w"), indent=1)


def zero(lam, y):
    r = [z.real for z in np.roots(np.polyfit(lam, y, 2)) if abs(z.imag) < 1e-12 and min(lam) < z.real < max(lam)]
    return float(r[0]) if r else float("nan")


def report():
    P = json.load(open(C / "sphere_predictions.json"))
    D = json.load(open(C / "large_spheres.json"))
    E, rows = [], []
    for Rt in sorted({r["Rt"] for r in D}):
        lam, y, p, se = [], [], [], []
        for o in P:
            v = sorted((r for r in D if r["Rt"] == Rt and abs(r["Lambda"] - o["Lambda"]) < 1e-9), key=lambda r: r["k"])
            if len(v) < 4:
                continue
            c, R = np.array([r["c4"] for r in v]), float(np.mean([r["Req"] for r in v]))
            g = slice(0, 3) if Rt == 40 else slice(3, 6)
            t = float(np.polyval(np.polyfit(np.array(o["R"][g]) - R, np.array(o["c4"][g]) + o["box_shift"][g][1], 2), 0))
            lam.append(o["Lambda"]), y.append(c.mean()), p.append(t), se.append(abs(c[::2].mean() - c[1::2].mean()) / 2)
            print(f"R {R:.2f} Lambda {o['Lambda']}: c4 {c.mean() * 1e4:+.3f} +- {se[-1] * 1e4:.3f} (each: {np.round(c * 1e4, 2)}) predicted {t * 1e4:+.3f} difference {(c.mean() - t) * 1e4:+.3f}e-4")
            rows.append(f"${o['Lambda']}$ & ${R:.1f}$ & ${t * 1e4:.2f}$ & ${c.mean() * 1e4:.2f}$ & ${(c.mean() - t) * 1e4:.2f}$\\\\")
        E += list(np.array(y) - np.array(p))
        if len(lam) == 3:
            s = [zero(lam, np.array(y) + np.random.default_rng(i).normal(size=3) * se) for i in range(4000)]
            print(f"R {Rt}: zero of c4 {zero(lam, y):.4f} +- {np.nanstd(s):.4f} (scatter over the initial radii), predicted {zero(lam, p):.4f}")
    print(f"{len(E)} means: rms difference {np.sqrt(np.mean(np.square(E))) * 1e4:.3f}, largest {np.abs(E).max() * 1e4:.3f}, mean {np.mean(E) * 1e4:+.3f}e-4")
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "table":
        measure(sys.argv[1])
    rows = report()
    if sys.argv[1:] == ["table"]:
        print("\n".join(rows))
