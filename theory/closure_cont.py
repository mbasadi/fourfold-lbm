"""Second construction of the size-independent flux: the continuous-orientation family of theory/cflat.py instead of the
fourteen rational orientations of theory/closure2.py. rho*(theta) and K(theta) of ten irrational orientations (5-41 degrees),
extended evenly about the axis and the diagonal (no averaged axis state enters), in the limit of slow flow; then
J = K (rho_l0 - rho*), zero mean, projected on cos 4theta. Usage: closure_cont.py -> data/closure/closure_cont.json
(closure_cont.py project: only repeats the projection from the stored rho* and K)."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import cflat
import closure_predict as cp
from o1_outer import amp_c, ext_even

ROOT = Path(__file__).resolve().parents[1]
CASES = {-5.5: (0.125, 0.1667, 0.25, 0.35), -5.0: (0.125, 0.1667, 0.25), -5.8: (0.1667, 0.25, 0.35, 0.5)}
NU, SLOW = 1 / 6, 30.0
SIG = {G: round(json.load(open(ROOT / "data/closure/virial_tension.json"))[f"G{G}"]["sigma"], 4) for G in CASES}
FAN = cflat.CFanSlab
THETAS = np.radians([5, 9, 13, 17, 21, 25, 29, 33, 37, 41]) + 0.00123
g = np.linspace(0, np.pi / 4, 4001)
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731


def project(G, lam, K, r):
    K, r = ext_even(THETAS, np.array(K)), ext_even(THETAS, np.array(r))
    m4 = float(2 * lam * amp_c(K * (avg(K * r) / avg(K) - r)))
    return dict(m4=m4, B=-NU * m4 / SIG[G])


def one(a):
    G, lam = a
    v = cp.VARIANTS[f"G{G}"]
    cflat.CFanSlab = partial(FAN, g=v["g"], rho_l=v["rho_l"], rho_v=v["rho_v"])
    kd = [cflat.kinetic(t, lam, q=2 * lam / SLOW, Jn=2e-4) for t in THETAS]
    K, r = [o["K"] for o in kd], [o["rho_star"] for o in kd]
    out = dict(G=G, Lambda=lam, **project(G, lam, K, r), err=max(o["err"] for o in kd), rho_star=r, K=K)
    print(G, lam, "m4 %.3e B %.2fe-4 err %.1e" % (out["m4"], out["B"] * 1e4, out["err"]), flush=True)
    return out


if __name__ == "__main__":
    F = ROOT / "data/closure/closure_cont.json"
    if "project" in sys.argv[1:]:
        res = [r | project(r["G"], r["Lambda"], r["K"], r["rho_star"]) for r in json.load(open(F))]
        print("\n".join(f"{r['G']} {r['Lambda']} m4 {r['m4']:.4e} B {r['B'] * 1e4:.2f}e-4" for r in res))
    else:
        with ProcessPoolExecutor(2) as ex:
            res = list(ex.map(one, [(G, x) for G in CASES for x in CASES[G]]))
    json.dump(res, open(F, "w"), indent=1)
