"""Drops with the eighth-order stencil at Lambda = 1/8 (G = -5.5) at low viscosity, tau+ = 1, 0.7, and 0.6, R = 20 and 40, four initial radii each (runs:
scripts/symmetric_jobs.py, low8_; plain time stepping). a4 of the equimolar surface, a8 of the density contour, and the Reynolds number of Sec. V B, against the same stencil
at tau+ = 4 (stencil_drops.json) and the lattice weights at Lambda = 1/4 (symmetric_drops.json for tau+ = 1, low_viscosity_lattice_drops.json for the others;
runs: scripts/symmetric_jobs.py, lat_).
low_viscosity.py [DIR] -> data/closure/low_viscosity_drops.json (without DIR: report)"""
import collections
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("scripts", "theory", "analysis")]
D = ROOT / "data/closure"
OUT = D / "low_viscosity_drops.json"


def measure(f):
    from an import load
    from interface_stress import conditions
    from harmonics import amplitudes

    lam, R, tau, k = re.match(r"low8_G-5.5_L([\d.]+)_R(\d+)_t([\d.]+)_k(\d)", f.stem).groups()
    N, tau = round((f.stat().st_size / 40) ** 0.5), float(tau)
    c, q = conditions(str(f), N, taup=tau, win=(5, int(0.6 * int(R))), G=-5.5), load(str(f), N)
    Re = max(abs(c["ut_v"]), abs(c["m_v"] / float(q[0][0, 0]))) * c["R"] * 3 / (tau - 0.5)
    return dict(stencil="8", Lambda=float(lam), Rt=int(R), taup=tau, k=int(k), R=c["R"], a4=c["a4_eq"], a8=amplitudes(str(f))["a8"], Re=float(Re), u_max=float(np.hypot(*q[1:3]).max()))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with ProcessPoolExecutor(2) as ex:
            json.dump(list(ex.map(measure, sorted(Path(sys.argv[1]).glob("low8_*.bin")))), open(OUT, "w"), indent=1)
    g = collections.defaultdict(list)
    for r in json.load(open(OUT)):
        g[r["Rt"], r["taup"]].append(r)
    for r in json.load(open(D / "stencil_drops.json"))["runs"]:
        if (r["stencil"], r["Lambda"]) == ("8", 0.125) and r["k"] < 4 and r["Rt"] in (20, 40):
            g[r["Rt"], 4.0].append(r)
    s = collections.defaultdict(list)
    for r in json.load(open(D / "symmetric_drops.json"))["runs"]:
        if (r["G"], r["Lambda"], r["taup"]) == (-5.5, 0.25, 1.0):
            s[r["Rt"], 1.0].append(r["a4_eq"])
    weak = collections.defaultdict(list)  # G = -5.0, R = 40
    for r in json.load(open(D / "low_viscosity_lattice_drops.json")):
        (s if r["G"] == -5.5 else weak)[r["Rt"], r["taup"]].append(r["a4"])
    for (R, tau), v in sorted(g.items(), key=lambda x: (x[0][0], -x[0][1])):
        a = np.array([r["a4"] for r in v]) * 1e4
        print(f"R {R} tau+ {tau}: n {len(v)}, a4 {a.mean():+.2f}e-4 (single drops {a.min():+.2f} to {a.max():+.2f}), a8 {np.mean([r.get('a8', np.nan) for r in v]) * 1e4:+.2f}, Re {np.mean([r.get('Re', np.nan) for r in v]):.1f}; lattice weights, Lambda 1/4: {np.mean(s[R, tau]) * 1e4:+.1f}e-4 (n {len(s[R, tau])})")
    for (R, tau), v in sorted(weak.items()):
        print(f"lattice weights, Lambda 1/4, G -5.0, R {R}, tau+ {tau}: {np.mean(v) * 1e4:+.1f}e-4 (n {len(v)})")
