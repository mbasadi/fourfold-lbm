"""Reading of the density contour at the lattice nodes for the spheres (on_nodes in theory/sphere_drop.py), added after the runs. The values that were stored
before the runs (sphere_predictions.json) are not changed.
sphere_nodes.py compute -> data/closure/sphere_nodes.json;  sphere_nodes.py: Table V, Table of the small spheres, zeros, with and without this term"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data/closure"
sys.path[:0] = [str(ROOT / "theory"), str(ROOT / "scripts")]


def one(a):
    from sphere_drop import drop

    o = drop(*a, nodes=True)
    print(a, f"{o['nodes'] * 1e4:.3f}e-4", flush=True)
    return dict(Lambda=a[0], R=a[1], nodes=o["nodes"], contour_minus_equimolar=o["contour"] - o["a4"])


def rows():
    """(Lambda, R, predicted before the runs, nodes, measured, error) of the large spheres"""
    N = json.load(open(C / "sphere_nodes.json"))
    P, D, out = json.load(open(C / "sphere_predictions.json")), json.load(open(C / "large_spheres.json")), []
    for Rt in (40, 60):
        for o in P:
            v = sorted((r for r in D if r["Rt"] == Rt and abs(r["Lambda"] - o["Lambda"]) < 1e-9), key=lambda r: r["k"])
            c, R, g = np.array([r["c4"] for r in v]), float(np.mean([r["Req"] for r in v])), slice(0, 3) if Rt == 40 else slice(3, 6)
            t = float(np.polyval(np.polyfit(np.array(o["R"][g]) - R, np.array(o["c4"][g]) + o["box_shift"][g][1], 2), 0))
            n = [q["nodes"] for q in N if abs(q["Lambda"] - o["Lambda"]) < 1e-9 and q["R"] == Rt][0]
            out.append((o["Lambda"], R, t, n, c.mean(), c.std(ddof=1) / 2))
    return np.array(out)


if __name__ == "__main__":
    small = json.load(open(C / "sphere_drop.json"))
    if sys.argv[1:] == ["compute"]:
        jobs = [(c["Lambda"], R) for c in small for R in c["R"]] + [(x, R) for x in (0.1, 0.2, 0.3) for R in (40.0, 60.0)]
        with ProcessPoolExecutor(2) as ex:
            json.dump(list(ex.map(one, jobs)), open(C / "sphere_nodes.json", "w"), indent=1)
    from sphere_test import zero

    T = rows()
    for t in T:
        print("Lambda %.1f R %.1f: before the runs %+.2f, read at the nodes %+.2f, spheres %+.2f(%.2f), differences %+.2f %+.2f" % (t[0], t[1], t[2] * 1e4, (t[2] + t[3]) * 1e4, t[4] * 1e4, t[5] * 1e4, (t[4] - t[2]) * 1e4, (t[4] - t[2] - t[3]) * 1e4))
    for name, d in (("before", T[:, 4] - T[:, 2]), ("nodes", T[:, 4] - T[:, 2] - T[:, 3])):
        print(name, "mean %.3f rms %.3f max %.3f (1e-4)" % tuple(1e4 * x for x in (d.mean(), np.sqrt((d**2).mean()), np.abs(d).max())))
    for k, R in ((slice(0, 3), 40), (slice(3, 6), 60)):
        print("zero at R", R, "spheres %.4f, before %.4f, nodes %.4f" % (zero(T[k, 0], T[k, 4]), zero(T[k, 0], T[k, 2]), zero(T[k, 0], T[k, 2] + T[k, 3])))
    N, E, bt, sub, lam = json.load(open(C / "sphere_nodes.json")), [], [], [], []
    for c in small:
        R, y = np.array(c["R"]), np.array(c["c4R"])
        n = np.array([[q["nodes"] for q in N if q["Lambda"] == c["Lambda"] and abs(q["R"] - r) < 1e-9][0] for r in R])
        fin = np.array([o["contour"] for o in c["theory"]]) - c["limit"]["contour"][0] + n
        t = (c["B_flat"] + fin) * R
        E += list((y - t) / R)
        lam.append(c["Lambda"]), bt.append((t[1] - t[0]) / (R[1] - R[0])), sub.append(np.mean((y / R - fin)[R > 18]))
        print(f"Lambda {c['Lambda']}: R {R.round(1)}, 1e3 c4R theory {(t * 1e3).round(1)} spheres {(y * 1e3).round(1)}, difference in c4 {((y - t) / R * 1e4).round(2)}e-4, nodes {(n * 1e4).round(2)}; B flat {c['B_flat'] * 1e4:.1f} spheres {sub[-1] * 1e4:.1f}, linear fit of the theory {bt[-1] * 1e4:.1f}")
    E = np.array(E)
    print("small spheres: mean %.2f rms %.2f max %.2f (1e-4)" % (E.mean() * 1e4, np.sqrt((E**2).mean()) * 1e4, np.abs(E).max() * 1e4))
    z = lambda y: float(np.interp(0, y, lam))  # noqa: E731
    print("zeros: linear fit of the theory %.3f, spheres minus finite-size part %.3f" % (z(bt), z(sub)))
