"""Test of the finite-size theory on drops that were run after the prediction (data/closure/round_drop.json, kind "blind"; commit 83ec31d).
Runs: scripts/symmetric_jobs.py (blind_*), tau+ = 4, drops held on a node, four initial radii a quarter apart, R = 14-60, boxes 8R.
Predicted: a4(R) = B(flat interfaces) + a1(R) - a1(infinity) at the mean radius of the four drops; force part and collision part from theory/round_drop.py.
blind_drops.py [DIR] -> data/closure/blind_drops.json (without DIR: report from the stored measurements)"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "analysis"), str(ROOT / "theory")]
OUT, F = ROOT / "data/closure/blind_drops.json", 3.5 / 3 / (1 / 6)
MODEL = {"m-0.5": "m-0.5", "m2": "m2", "m0": "G-5.25"}


def measure(f):
    from an import load
    from interface_stress import conditions

    m, g, lam, R, k = re.match(r"blind_(m[\d.-]+)_G(-[\d.]+)_L([\d.]+)_R(\d+)_k(\d)", f.stem).groups()
    N = round((f.stat().st_size / 40) ** 0.5)
    c = conditions(str(f), N, taup=4.0, win=(5, int(0.6 * int(R))), G=float(g))
    return dict(model=MODEL[m], Lambda=float(lam), Rt=int(R), k=int(k), R=c["R"], a4=c["a4_eq"], contour=c["a4"], m=(c["m_l"] + c["m_v"]) / 2 * F, u_max=float(np.hypot(*load(str(f), N)[1:3]).max()))


def theory(a):
    from round_drop import drop

    o = drop(*a)
    return {k: o[k] for k in ("R", "a4", "aF", "aC", "m", "contour")}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        pred = {(c["model"], c["Lambda"]): c for c in json.load(open(ROOT / "data/closure/round_drop.json")) if c["kind"] == "blind"}
        with ProcessPoolExecutor(2) as ex:
            runs = list(ex.map(measure, sorted(Path(sys.argv[1]).glob("blind_*_k?.bin"))))
            rows = []
            for key, c in pred.items():
                for Rt in sorted({r["Rt"] for r in runs}):
                    v = sorted([r for r in runs if (r["model"], r["Lambda"], r["Rt"]) == (*key, Rt)], key=lambda r: r["k"])
                    if v:
                        a = np.array([r["a4"] for r in v])
                        rows.append(dict(model=key[0], Lambda=key[1], Rt=Rt, n=len(v), R=float(np.mean([r["R"] for r in v])), a4=float(a.mean()), scatter=float(a.std(ddof=1)), contour=float(np.mean([r["contour"] for r in v])), m=float(np.mean([r["m"] for r in v])),
                                         u_max=max(r["u_max"] for r in v), B=c["B"], shift=c["B"] - c["limit"]["a4"][0]))
            for r, t in zip(rows, ex.map(theory, [(r["model"], r["Lambda"], r["R"]) for r in rows])):
                r["theory"] = t
        json.dump(dict(runs=runs, rows=rows), open(OUT, "w"), indent=1)
    d = json.load(open(OUT))
    E = []
    for key in dict.fromkeys((r["model"], r["Lambda"]) for r in d["rows"]):
        v = [r for r in d["rows"] if (r["model"], r["Lambda"]) == key]
        R = np.array([r["R"] for r in v])
        y, t = np.array([r["a4"] for r in v]), np.array([r["theory"]["a4"] + r["shift"] for r in v])
        fc, C = np.array([r["theory"]["aF"] for r in v]), np.array([r["theory"]["aC"] + r["shift"] for r in v])
        A = lambda z, s=R < 45: np.polyfit(R[s], (z * R)[s], 1)[1]  # noqa: E731,B023
        E += list(zip(R, (y - t) * R, y - t, [key[1]] * len(R)))
        print(f"{key[0]:7s} Lambda {key[1]:<5g} R {R.round(1)}\n   a4R drops {(y * R).round(4)}\n   predicted {(t * R).round(4)}\n   difference {((y - t) * R).round(4)}  (a4, 1e-4: {((y - t) * 1e4).round(2)}); scatter of the four radii in a4R {np.array([r['scatter'] * r['R'] for r in v]).round(3)}"
              f"\n   drops minus collision part, x R {((y - C) * R).round(4)}; predicted force part {(fc * R).round(4)}\n   A (R = 14-40): drops {A(y):+.4f}, predicted {A(t):+.4f}; flux m (1e-4) drops {np.array([r['m'] * 1e4 for r in v]).round(2)} theory {np.array([r['theory']['m'] * 1e4 for r in v]).round(2)}; u_max {max(r['u_max'] for r in v):.1e}")
    E = np.array(E)
    for n, s in (("all", E[:, 0] > 0), ("R <= 45", E[:, 0] < 45), ("without Lambda 0.6", E[:, 3] < 0.5), ("Lambda 0.6", E[:, 3] > 0.5)):
        print(f"{n}: {s.sum()} averages, rms difference {np.sqrt((E[s, 2] ** 2).mean()):.2e} in a4, {np.sqrt((E[s, 1] ** 2).mean()):.4f} in a4R, largest {abs(E[s, 1]).max():.4f} in a4R")
