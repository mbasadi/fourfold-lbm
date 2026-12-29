"""Reynolds number of the vapor flow and effect of the terms of second order in the velocity, both measured on the large drops (Sec. VI B, SM Sec. S6).
Re = u R/nu with u the larger of the fourfold normal and tangential velocities of the vapor at the interface (outer Stokes fit, first initial radius).
Effect on a4 (equimolar surface): 9/8 [a4(tau+ = 1) - a4(2)] and 49/40 [a4(2) - a4(4)], averaged over the common initial radii.
Usage: reynolds_drops.py DIR (fields of scripts/symmetric_jobs.py) -> data/closure/reynolds_drops.json; without DIR, report."""
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("scripts", "theory", "analysis")]
OUT = ROOT / "data/closure/reynolds_drops.json"


def reynolds(path):
    from an import load
    from interface_stress import conditions
    from symmetric_drops import parse

    tau, G, lam, R, _ = parse(path)
    N = (6 if R >= 90 else 8) * R
    c = conditions(str(path), N, taup=tau, win=(5, int(0.6 * R)), G=G)
    rho_v = float(load(str(path), N)[0][0, 0])
    return (G, round(lam, 3), R, tau), float(max(abs(c["ut_v"]), abs(c["m_v"] / rho_v)) * c["R"] * 3 / (tau - 0.5))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        files = [p for p in sorted(Path(sys.argv[1]).glob("*.bin")) if p.name.startswith(("G-", "T2_G-")) and p.stem.endswith("_k0")]
        with ProcessPoolExecutor() as e:
            Re = dict(e.map(reynolds, files))
        a = collections.defaultdict(dict)
        for q in json.load(open(ROOT / "data/closure/symmetric_drops.json"))["runs"]:
            a[q["G"], round(q["Lambda"], 3), q["Rt"], q["taup"]][q["k"]] = q["a4_eq"]
        rows = []
        for (G, lam, R, t), v in sorted(a.items()):
            w = a.get((G, lam, R, 2 * t), {})
            k = set(v) & set(w)
            if t < 4 and k:
                rows.append(dict(G=G, Lambda=lam, R=R, taup=t, n=len(k), Re=Re[G, lam, R, t], effect=float(np.mean([v[i] - w[i] for i in k]) * (9 / 8 if t == 1 else 49 / 40))))
        json.dump(rows, open(OUT, "w"), indent=1)
    rows = json.load(open(OUT))
    for hi in (5, 10, 15, 20):
        s = [r for r in rows if r["Re"] < hi]
        m = max(s, key=lambda r: abs(r["effect"]))
        print(f"Re < {hi}: {len(s)} cases, largest effect {m['effect'] * 1e4:+.2f}e-4 (G {m['G']}, Lambda {m['Lambda']}, R {m['R']}, tau+ {m['taup']}, Re {m['Re']:.1f})")
    print("largest Re at R = 60, tau+ = 1:", {G: round(max(r["Re"] for r in rows if (r["G"], r["R"], r["taup"]) == (G, 60, 1)), 1) for G in (-5.0, -5.5, -5.8)})
