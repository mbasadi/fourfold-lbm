"""Free drops at low viscosity against the same drops held on a node (runs: scripts/free_jobs.py). For each run: where the drop ends (node, cell center, or
moving), how far it has travelled, its speed, the last change of the density in 10^4 steps, and a4 of the equimolar surface, free and held.
free_drops.py HELD FREE -> data/closure/free_low_viscosity.json (without arguments: report)"""
import collections
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("theory", "analysis")]
OUT = ROOT / "data/closure/free_low_viscosity.json"


def one(a):
    from an import load
    from drop_diagnostics import analyse

    held, free = a
    st, lam, tau, R, k = re.match(r"(\w)_L([\d.]+)_t([\d.]+)_R(\d+)_([kc]\d)", free.stem).groups()
    N = 8 * int(R)
    rows = [[float(x) for x in re.findall(r"t (\d+) center (\S+) (\S+) moved (\S+) umax (\S+) change (\S+)", line)[0]] for line in open(free.with_suffix(".log"))]
    t, x, y, moved, umax, change = np.array(rows).T
    steady = moved[-1] < .05  # displacement in the last 10^4 steps, in lattice units (the slowest drop still settles; those that travel move by more than 2)
    f = np.abs([(x[-1] + .25) % 1 - .25, (y[-1] + .25) % 1 - .25])
    place = ("node" if f.max() < .05 else "cell center" if np.abs(f - .5).max() < .05 else "other") if steady else "moving"
    out = dict(stencil=st, Lambda=float(lam), taup=float(tau), Rt=int(R), k=int(k[1]), start="node" if k[0] == "k" else "cell center", steps=int(t[-1]), end=place, path=float(moved.sum()), left_node=float(t[np.argmax(np.cumsum(moved) > .1)]) if moved.sum() > .1 else None,
               displacement=moved.tolist(), last_change=float(change[-1]), u_max=float(umax[-1]))
    m = analyse(str(held), N)[0]
    out.update(R=float(m["Req"]), a4_held=float(m["a4_eq"]))
    m = analyse(str(free), N)[0]
    q = load(str(free), N)
    liq = q[0] > 1.2
    out.update(a4_free=float(m["a4_eq"]), speed=float(np.hypot(*[(q[0] * q[i])[liq].sum() / q[0][liq].sum() for i in (1, 2)])), momentum=float(np.hypot(*[(q[0] * q[i]).sum() for i in (1, 2)])))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 2:
        fs = sorted(Path(sys.argv[2]).glob("*.bin"))
        with ProcessPoolExecutor(2) as ex:
            json.dump(list(ex.map(one, [(Path(sys.argv[1]) / f.name, f) for f in fs])), open(OUT, "w"), indent=1)
    g = collections.defaultdict(list)
    for r in json.load(open(OUT)):
        g[r["stencil"], r["Lambda"], r["taup"], r["Rt"], r["start"]].append(r)
    for key, v in sorted(g.items()):
        print(key, "mean a4 (1e-4): held %+.2f free %+.2f" % tuple(np.mean([r[q] for r in v]) * 1e4 for q in ("a4_held", "a4_free")))
        for r in v:
            print(f"   k {r['k']}: {r['end']:11s} steps {r['steps']} path {r['path']:.2f} left the node at {r['left_node']} last step {r['displacement'][-1]:.1e} change {r['last_change']:.1e}  a4 held {r['a4_held'] * 1e4:+.2f} free {r['a4_free'] * 1e4:+.2f} u_max {r['u_max']:.4f} speed {r['speed']:.4f} momentum {r['momentum']:.0e}")
