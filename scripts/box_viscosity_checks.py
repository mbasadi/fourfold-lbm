"""Two checks on node-held drops (scripts/symmetric_jobs.py, last block):
 box   G = -5.0, Lambda = 1/4, tau+ = 1: a4 and flux in boxes of side 16R against 8R. The equimolar radius shifts with the
       box, so the 8R values are taken at the same radius from the quadratic fit of the 8R data in 1/R.
 visc  G = -5.5, Lambda = 0.2, R = 20.3: a4 R and peak velocity against tau+.
Usage: box_viscosity_checks.py DIR -> data/closure/box_viscosity_checks.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "analysis"), str(ROOT / "theory")]
import an  # noqa: E402
from interface_stress import conditions  # noqa: E402

D, NU, SIG, QK = ROOT / "data/closure", 1 / 6, 0.0334 / 0.9277, -0.5807
g = [complex(*x) for x in json.load(open(D / "axis_band_G-5.0.json"))["g"]]
S = json.load(open(D / "symmetric_drops.json"))
ref = [f for f in S["fits"] if (f["G"], f["Lambda"], f["set"]) == (-5.0, 0.25, "tau1")][0]
x = 1 / np.array(ref["R"])
fa, fm = np.polyfit(x, np.array(ref["a4R"]) * x, 2), np.polyfit(x, ref["m"], 2)
out = dict(box=[], visc=[])
dirn = Path(sys.argv[1])
for R in (20, 30, 40):
    v = []
    for k in range(4):
        f = dirn / f"box_G-5.0_L0.25_R{R}_k{k}.bin"
        if not f.exists():
            continue
        c = conditions(str(f), 16 * R, win=(5, int(0.6 * R)), G=-5.0)
        s0 = c["R"] * (1 + c["a4"])
        dm = -(8 * QK / (np.pi * np.sqrt(c["R"]))) * sum((g[n] * np.exp(2j * np.pi * n * s0 - 1j * np.pi / 4)).real / np.sqrt(n) for n in range(1, 9))
        a, m = c["a4"] + NU * dm / SIG, (c["m_l"] + c["m_v"]) / 2 - dm
        v.append((c["R"], a, m, a - np.polyval(fa, 1 / c["R"]), m - np.polyval(fm, 1 / c["R"])))
    if len(v) == 4:
        v = np.array(v)
        o = dict(R0=R, R=v[:, 0].mean(), a4=v[:, 1].mean(), m=v[:, 2].mean(), d_a4=v[:, 3].mean(), d_a4_se=v[:, 3].std(ddof=1) / 2, d_m=v[:, 4].mean())
        out["box"].append(o)
        print(f"R {o['R']:.2f} box {16 * R}: a4 {o['a4']*1e4:.2f} change from 8R {o['d_a4']*1e4:+.2f}({o['d_a4_se']*1e4:.2f}), flux change {o['d_m']*1e4:+.2f} (1e-4)")
for t in (2.0, 1.0, 0.7, 0.6):
    a = an.load(str(dirn / f"visc_G-5.5_L0.2_t{t}.bin"), 160)
    o = an.measure(a[0])
    out["visc"].append(dict(taup=t, R=o["Req"], a4R=o["a4"] * o["Req"], umax=float(np.hypot(a[1], a[2]).max())))
    print(out["visc"][-1])
json.dump(out, open(D / "box_viscosity_checks.json", "w"), indent=1)
