"""Two checks on node-held drops (scripts/symmetric_jobs.py, last block):
 box   G = -5.0, Lambda = 1/4, tau+ = 1: a4 and flux in boxes of side 16R against 8R. The equimolar radius shifts with the
       box, so the 8R values are taken at the same radius from the quadratic fit of the 8R data in 1/R.
 box6  Lambda = 1/4, R = 40 and 60, three interaction strengths: boxes of side 6R against 8R.
 box8  R = 90, tau+ = 2, k = 0 and 2, four cases: boxes of side 8R against the 6R boxes of the large drops, for a4 and for nu m (as in
       symmetric_drops.py, at the same radius).
 visc  G = -5.5, Lambda = 0.2, R = 20.3: a4 R and peak velocity against tau+.
Usage: box_viscosity_checks.py DIR -> data/closure/box_viscosity_checks.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "analysis"), str(ROOT / "theory"), str(ROOT / "scripts")]
import an  # noqa: E402
from interface_stress import conditions  # noqa: E402
from symmetric_drops import corrected  # noqa: E402

D, NU, SIG, QK = ROOT / "data/closure", 1 / 6, 0.0359, -0.5807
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
# boxes of side 6R against 8R (Lambda = 1/4, tau+ = 1, two offsets): both without their lattice-offset term, at the same radius
QKS = {-5.5: -0.5078, -5.0: -0.5807, -5.8: -0.4702}
out["box6"] = []
for G, t in ((-5.0, "_G-5.0"), (-5.5, ""), (-5.8, "_G-5.8")):
    gG = [complex(*z) for z in json.load(open(D / f"axis_band{t}.json"))["g"]]
    rf = [f for f in S["fits"] if (f["G"], f["Lambda"], f["set"]) == (G, 0.25, "tau1")][0]
    xr = 1 / np.array(rf["R"])
    pf = np.polyfit(xr, np.array(rf["a4R"]) * xr, 2)

    def cor(R, a4):
        s0 = R * (1 + a4)
        return a4 + NU / rf["sigma"] * -(8 * QKS[G] / (np.pi * np.sqrt(R))) * sum((gG[n] * np.exp(2j * np.pi * n * s0 - 1j * np.pi / 4)).real / np.sqrt(n) for n in range(1, 9))

    for R in (40, 60):
        d = []
        for k in (0, 2):
            c = conditions(str(dirn / f"box6_G{G}_L0.25_R{R}_k{k}.bin"), 6 * R, win=(5, int(0.6 * R)), G=G)
            r = [r for r in S["runs"] if (r["taup"], r["G"], r["Lambda"], r["Rt"], r["k"]) == (1.0, G, 0.25, R, k)][0]
            d.append(cor(c["R"], c["a4"]) - cor(r["R"], r["a4"]) - np.polyval(pf, 1 / c["R"]) + np.polyval(pf, 1 / r["R"]))
        out["box6"].append(dict(G=G, R=R, d_a4=float(np.mean(d))))
        print(f"box 6R against 8R: G {G} R {R}: change of a4 {np.round(np.array(d) * 1e4, 2)} (1e-4)")
out["box8"] = []
for G, lam in ((-5.0, 0.25), (-5.5, 0.25), (-5.8, 0.25), (-5.5, 0.125)):
    f = [f for f in S["fits"] if (f["G"], f["Lambda"], f["set"]) == (G, lam, "slow")][0]
    d = []
    for k in (0, 2):
        r = [r for r in S["runs"] if (r["taup"], r["G"], r["Lambda"], r["Rt"], r["k"]) == (2.0, G, lam, 90, k)][0]
        c = conditions(str(dirn / f"box8_G{G}_L{lam}_R90_k{k}.bin"), 720, taup=2.0, win=(5, 54), G=G)
        q = dict(G=G, R=c["R"], a4=c["a4"], a4_eq=c["a4_eq"], m_l=3 * c["m_l"], m_v=3 * c["m_v"])
        a, b = corrected(q), corrected(r)
        t = [np.polyval(np.array(f[n + "_cub_coef"])[::-1], 1 / a[0]) - np.polyval(np.array(f[n + "_cub_coef"])[::-1], 1 / b[0]) for n in ("B", "m0")]
        d.append([a[1] - b[1] - t[0], (a[2] - b[2] - t[1]) * NU / f["sigma"]])
    out["box8"].append(dict(G=G, Lambda=lam, d_a4=np.mean(d, 0)[0], d_num=np.mean(d, 0)[1]))
    print(f"box 8R against 6R, R 90: G {G} Lambda {lam}: change of a4 {np.round(np.array(d)[:, 0] * 1e4, 3)}, of nu m/sigma {np.round(np.array(d)[:, 1] * 1e4, 3)} (1e-4)")
for t in (2.0, 1.0, 0.7, 0.6):
    a = an.load(str(dirn / f"visc_G-5.5_L0.2_t{t}.bin"), 160)
    o = an.measure(a[0])
    out["visc"].append(dict(taup=t, R=o["Req"], a4R=o["a4"] * o["Req"], umax=float(np.hypot(a[1], a[2]).max())))
    print(out["visc"][-1])
json.dump(out, open(D / "box_viscosity_checks.json", "w"), indent=1)
