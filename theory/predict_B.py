"""Prediction of the large-drop anisotropy B from flat interfaces alone, for the map2 variants.

B ~ k (rho_v of the diagonal steady state - top of the axis band). The zero of B, Lambda*, needs no
constant: it is where the diagonal state crosses the top of the axis band. k ~ 0.75 is calibrated on
map1 (G = -5.5, D2Q9 force stencil). Output: data/predict_B.json
"""

import json
from pathlib import Path

import numpy as np
from flat1d import Flat

VARIANTS = {
    "map1": (-5.5, 2.2469301651685667, 0.055759661281720184, "0"),
    "G-5.0": (-5.0, 1.888335, 0.119346, "0"),
    "G-5.8": (-5.8, 2.449582, 0.031463, "0"),
    "stencil6": (-5.5, 2.2469301651685667, 0.055759661281720184, "6"),
    "stencil8": (-5.5, 2.2469301651685667, 0.055759661281720184, "8"),
}
LAMS = [0.0625, 0.1, 1 / 6, 0.2, 0.25, 0.3, 0.35, 0.5625, 1.0, 2.25]


def axis_band(g, rl, rv, st, n=64, positions=24):
    fl = Flat((1, 0), n, 0.25, g=g, rho_l=rl, rho_v=rv, stencil=st)
    r, J, res = fl.solve()
    fl = Flat((1, 0), n, 0.25, g=g, rho_l=r.max(), rho_v=r.min(), stencil=st)
    r, J, res = fl.solve()
    m0, dm = r.sum(), 2 * (r.max() - r.min())
    vals = [r.min()] if res < 1e-10 else []
    for t in np.linspace(0, 1, positions + 1)[1:]:
        fl2 = Flat((1, 0), n, 0.25, g=g, rho_l=fl.rho_l, rho_v=fl.rho_v, stencil=st)
        r2, J2, res2 = fl2.solve(r0=r, J0=J, mass=m0 + t * dm)
        if res2 < 1e-10:
            vals.append(r2.min())
            r, J = r2, J2
    return min(vals), max(vals), fl.rho_l, fl.rho_v


def diag(lam, g, rl, rv, st, n=64):
    fl = Flat((1, 1), n, lam, g=g, rho_l=rl, rho_v=rv, stencil=st)
    r, J, res = fl.solve()
    return r.min(), res


if __name__ == "__main__":
    out = {}
    for name, (g, rl, rv, st) in VARIANTS.items():
        lo, hi, rl2, rv2 = axis_band(g, rl, rv, st)
        d = {lam: diag(lam, g, rl2, rv2, st) for lam in LAMS}
        mism = {lam: d[lam][0] - hi for lam in LAMS}
        lams = np.array(LAMS)
        m = np.array([mism[x] for x in LAMS])
        k = np.where(np.diff(np.sign(m)))[0]
        zero = (
            float(
                lams[k[0]]
                + (lams[k[0] + 1] - lams[k[0]]) * (-m[k[0]]) / (m[k[0] + 1] - m[k[0]])
            )
            if len(k)
            else None
        )
        out[name] = {
            "axis_band": [lo, hi],
            "diag": {str(x): d[x][0] for x in LAMS},
            "mismatch": {str(x): mism[x] for x in LAMS},
            "Lambda_star": zero,
            "B_pred_k075": {str(x): 0.75 * mism[x] for x in LAMS},
        }
        print(
            f"{name}: axis band [{lo:.5f}, {hi:.5f}]  Lambda* = {zero}  mismatch: "
            + " ".join(f"{x:.3g}:{mism[x]:+.4f}" for x in LAMS),
            flush=True,
        )
    Path(__file__).resolve().parents[1].joinpath("data", "predict_B.json").write_text(
        json.dumps(out, indent=1)
    )
