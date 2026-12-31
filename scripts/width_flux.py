"""Size-independent anisotropy against the width of the interface, from flat interfaces that carry a flux (as theory/closure_cont.py and theory/zero_formula.py flux):
the interface widened by a weaker attraction (G = -5.5, -5.0, -4.8, -4.4 with the lattice weights) and by the stencils of Lulli and Ching isotropic to sixth order
(e4 = 2/5, 4/5, 6/5, 9/5 at G = -5.5). Slabs and grids of the list CASES in theory/zero_formula.py, plateaus read at 4-5 widths from the interface.
width_flux.py [compute] -> data/closure/width_flux.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
OUT = ROOT / "data/closure/width_flux.json"
NAMES = ("G-5.5", "G-5.0", "G-4.8", "G-4.4", "6", "e0.8", "e1.2", "e1.8")
EIGHT = ("8", "8_G-4.8", "8_G-4.4")  # the eighth-order stencil at Lambda = 1/8 and other strengths of the interaction


def one(a):
    import cflat
    import zero_formula as z
    from flat1d import force_stencil
    from tension_stencil import sigma

    name, lam = a
    st, G, e4, an, rl, rv, _, _, _ = z.CASES[name]
    W = z.formula(G, e4, an)["width"]
    L, h = (96.0, 0.25) if W < 3.3 else (max(128.0, 16 * np.ceil(32 * W / 16)), 0.5)
    base = z.FAN
    cflat.CFanSlab = partial(base, g=G, rho_l=rl, rho_v=rv)
    if not hasattr(base, "_plateau"):
        base._plateau = base.plateau
    dep = (2.6 * W, 3.6 * W) if W >= 3.3 else (10.0, 16.0)  # bulk plateau read further from a wide interface; set anew for every case
    base.plateau = lambda s, r, J, z1, side, depth=dep: base._plateau(s, r, J, z1, side, depth)
    kd = [cflat.kinetic(t, lam, q=2 * lam / 30, Jn=2e-4, L=L, h=h, stencil=st) for t in z.TH]
    K, r = (z.ext_even(z.TH, np.array([o[k] for o in kd])) for k in ("K", "rho_star"))
    m4 = float(2 * lam * z.amp_c(K * (np.trapezoid(K * r, z.g) / np.trapezoid(K, z.g) - r)))
    sig = float(np.mean([sigma(n, 0.25, dict(g=G, rho_l=rl, rho_v=rv), force_stencil(st), n=int(max(64, 24 * W)), positions=8) for n in ((1, 0), (1, 1))]))
    o = dict(name=name, G=G, e4=e4, stencil=st, Lambda=lam, width=float(W), L=float(L), rho4=float(z.amp_c(r)), K_Lambda=float(np.mean(K) * lam), sigma=sig, B=-m4 / 6 / sig, err=max(x["err"] for x in kd))
    print(f"{name:6s} W {W:.2f} L {L:.0f} Lambda {lam}: rho4* {o['rho4'] * 1e4:+.2f}e-4, K Lambda {o['K_Lambda']:.3f}, sigma {sig:.4f}, B {o['B'] * 1e4:+.2f}e-4, err {o['err']:.0e}", flush=True)
    return o


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        json.dump(list(ex.map(one, [(n, x) for x in (0.125, 0.25) for n in NAMES] + [(n, 0.125) for n in EIGHT] + [(n, 0.5) for n in ("6", "e0.8", "e1.2", "e1.8")])), open(OUT, "w"), indent=1)
