"""Two published tests repeated with our solvers -> data/closure/literature_checks.json
 flat    Guo, Zheng, and Shi, PRE 83, 036707 (2011): a flat slab disturbed at random by 1 %, 1e5 steps (solver/flat_relax.c), here with the
         Shan-Chen force. The velocity is split into the mean of two successive steps and an alternating part.
 laplace Yu and Fan, PRE 82, 046708 (2010), Fig. 3: bubbles at G = -5.0 with 1/R = 0.05-0.1 (solver/sc2d_sym.c, densities exchanged),
         box 100. They report the slope 0.041 of a linear fit.
 peak    Lulli et al., PRE 103, 063309 (2021), Fig. 5: largest velocity of drops with psi = exp(-1/rho), G/3 = -3.6, tau = 1, R = 51, for four
         force stencils (box 256; theirs 255). Only this part: literature_checks.py peak
Usage: make solver/flat_relax solver/sc2d_sym; python3 scripts/literature_checks.py"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import an  # noqa: E402

WORK = Path(os.environ.get("FOURFOLD_WORK", "work"))
WORK.mkdir(exist_ok=True)
OUT = ROOT / "data/closure/literature_checks.json"


def peak():
    sys.path.insert(0, str(ROOT / "theory"))
    from fractions import Fraction as F
    W = {"6": (F(4, 15), F(1, 10), F(1, 120), 0, 0), "6p": (F(19, 60), F(1, 15), -F(1, 240), F(1, 120), -F(1, 480)),
         "8": (F(4, 21), F(4, 45), F(1, 60), F(2, 315), F(1, 5040)), "8p": (F(4, 15), F(4, 105), -F(1, 420), F(2, 105), -F(1, 336))}
    res = {}
    for st, pub, rho in (("6", 0.022, ("3.2094", "0.3252")), ("6p", 0.019, ("3.2094", "0.3252")), ("8", 0.014, ("3.2348", "0.3399")), ("8p", 0.012, ("3.2348", "0.3399"))):
        f = WORK / f"peak_{st}.bin"
        env = os.environ | dict(STENCIL=" ".join("%.17g" % float(x) for x in W[st]), EXPINV="1", RRE="600")
        subprocess.run([ROOT / "solver/sc2d_sym", "256", "51", "0", "100000", "1e-9", f, "1.0", "0.25", "-10.8", *rho], check=True, stdout=subprocess.DEVNULL, env=env)
        u = np.hypot(*an.load(str(f), 256)[1:3]).max() * 3**0.5
        res[st] = dict(u_max_over_cs=float(u), published=pub)
        print(st, res[st], flush=True)
    return res


if sys.argv[1:] == ["peak"]:
    out = json.load(open(OUT))
    out["peak"] = peak()
    json.dump(out, open(OUT, "w"), indent=1)
    sys.exit()
out = dict(flat=[], laplace={})
for N, a, b, tp, lam in ((100, 1, 0, 1.25, 0.5625), (100, 1, 0, 1.0, 0.1667), (101, 1, 0, 1.0, 0.1667), (100, 1, 1, 1.25, 0.5625), (100, 1, 1, 1.0, 0.1667)):
    v = subprocess.run([ROOT / "solver/flat_relax", *map(str, (N, a, b, tp, lam, -5.5, 2.24693, 0.0557597, 100000))], capture_output=True, text=True, check=True).stdout.split("\n")[-2].split()
    o = dict(N=N, normal=[a, b], taup=tp, Lambda=lam, u_max=float(v[2]), u_steady=float(v[4]), u_alternating=float(v[6]))
    out["flat"].append(o)
    print(o, flush=True)
p = lambda r: r / 3 - 5.0 / 6 * (1 - np.exp(-r)) ** 2  # noqa: E731
T = []
for R in (13, 14, 15, 17, 19, 21):  # initial radii; the equilibrium radii are smaller
    f = WORK / f"bubble_{R}.bin"
    subprocess.run([ROOT / "solver/sc2d_sym", "100", str(R + 0.3), "0", "150000", "1e-10", f, "1.0", "0.25", "-5.0", "0.119346", "1.888335"], check=True, stdout=subprocess.DEVNULL)
    r = an.load(str(f), 100)[0]
    ri, ro = r[50, 50], r[0, 0]
    T.append((100 * np.sqrt((r.mean() - ro) / (ri - ro) / np.pi), p(ro) - p(ri)))
T = np.abs(np.array(T))
x = 1 / T[:, 0]
c = np.polyfit(x, T[:, 1] / x, 1)
out["laplace"] = dict(R=T[:, 0].tolist(), dp=T[:, 1].tolist(), slope=float(np.polyfit(x, T[:, 1], 1)[0]), through_origin=float((x @ T[:, 1]) / (x @ x)), limit=float(c[1]))
print("R", T[:, 0].round(2), "R dp", (T[:, 1] * T[:, 0]).round(5), "\nslope of dp against 1/R %.4f (Yu and Fan: 0.041), through the origin %.4f; R dp extrapolated to 1/R = 0: %.4f (virial 0.0359)" % (out["laplace"]["slope"], out["laplace"]["through_origin"], c[1]))
out["peak"] = peak()
json.dump(out, open(OUT, "w"), indent=1)
