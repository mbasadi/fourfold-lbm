"""Surface-of-tension moment of flat interfaces carrying a through-flux, and the layer part of the
displacement A predicted from it.

On a large drop the interface at orientation theta carries the reduced flux J(theta) = K (rho_l0 - rho*)
of the flux closure (theory/closure2.py). Its layer moment is M(theta) = M0(theta) + J(theta) dM/dJ(theta),
with M0 from the steady slab (theory/layer_moment.py) and dM/dJ from the fan slab (theory/fan1d.py) at
+-Jn, the exact lattice stress, and the bulk stress of each phase subtracted on its side of the equimolar
surface. Exact layer balance: A_res = -M_4 / sigma.
Usage: flux_moment.py LAMBDA [LAMBDA ...]   (writes data/closure/flux_moment.json)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
import closure_predict as cp  # noqa: E402
import layer_moment as lm  # noqa: E402
from fan1d import FanSlab  # noqa: E402
from flat1d import Flat  # noqa: E402


def right_interface_moment(fs, r, J, k, n, margin=8.0, edge=3.0):
    f, fstar, F, u = lm.populations(fs, r, J)
    segs, _ = lm.segments(fs, r, fstar)
    zc, g, rho, dz = lm.smoothed_profiles(segs, r, k, n)
    # P_nn profile (constant between the fans)
    pn = lm.pnn_profile(segs, k, n)
    z0, z1 = (n / 2) / k + margin, n / k - margin  # liquid centre + margin .. vapour centre - margin
    ut = fs.th @ u
    sig, M, ze = lm.excess_moment(zc, g, rho, dz, z0, z1, k, n, r, ut)
    gl = gv = 0.0
    lines = np.arange(int(np.ceil(z0 * k)), int(z1 * k) - 1)
    return dict(sigma=sig, M=M, ze=ze, pnn_var=float(np.ptp(pn[lines % n])), bulk_l=gl, bulk_v=gv)


def solve(fs, r0, J0, mass, Jn):
    fs.Jn = Jn
    x0 = np.concatenate([r0, J0.ravel(), [0.0]])
    sol = least_squares(lambda x: fs.residual_full(x, mass), x0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=600)
    x = sol.x
    err = np.abs(fs.residual_full(x, mass)).max()
    fs.A = x[-1]
    return x[: fs.n], x[fs.n:-1].reshape(fs.d, fs.n), err


def dM_dJ(normal, lam, Jn=2e-4, n_phys=96, mass_shift=0.0):
    q = 2 * lam
    k = float(np.hypot(*normal))
    n = int(round(n_phys * k))
    kw = {a: b for a, b in cp.KW.items()}
    fs = FanSlab(normal, n, lam, q=q, **kw)
    fs.A = 0.0
    r_s, J_s, _ = Flat.solve(fs, fs.initial())
    if mass_shift:
        r_s, J_s, _ = Flat.solve(fs, r_s, J_s, mass=r_s.sum() + mass_shift * 2 * (r_s.max() - r_s.min()) / k)
    c1, _ = fs.interfaces(r_s)
    fs.pin = (c1, r_s[c1])
    mass = r_s.sum()
    m0 = right_interface_moment(fs, r_s, J_s, k, n)
    out = []
    for s in (+1, -1):
        r, J, err = solve(fs, r_s, J_s, mass, s * Jn)
        mm = right_interface_moment(fs, r, J, k, n)
        out.append((mm, err))
    (mp, ep), (mn, en) = out
    return dict(normal=list(normal), theta=float(np.arctan2(normal[1], normal[0])), M0=m0["M"], sigma0=m0["sigma"],
                dMdJ=(mp["M"] - mn["M"]) / (2 * Jn), dsigdJ=(mp["sigma"] - mn["sigma"]) / (2 * Jn),
                err=max(ep, en), pnn_var=max(mp["pnn_var"], mn["pnn_var"]), curv=(mp["M"] + mn["M"] - 2 * m0["M"]) / (2 * Jn))


if __name__ == "__main__":
    from closure2 import ORIENT_FULL

    rho0 = {round(p["Lambda"], 4): p["rho_l0"] for p in json.load(open(ROOT / "data/closure/closure2_G-5.5.json"))}
    orient = {}
    for line in open(ROOT / "data/closure/orient_G-5.5.jsonl"):
        o = json.loads(line)
        orient[(round(o["Lambda"], 4), tuple(o["normal"]))] = o
    LM = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/layer_moment.json"))}
    res = []
    for lam in map(float, sys.argv[1:]):
        L4 = round(lam, 4)
        rows = []
        for nrm in [(1, 0)] + ORIENT_FULL:
            band = nrm in ((1, 0), (1, 1))
            ds = [dM_dJ(nrm, lam, mass_shift=s / 4) for s in range(4)] if band else [dM_dJ(nrm, lam)]
            d = dict(ds[0])
            for key in ("M0", "sigma0", "dMdJ", "dsigdJ", "err", "pnn_var", "curv"):
                d[key] = float(np.mean([x[key] for x in ds]))
            o = orient[(L4, nrm)] if (L4, nrm) in orient else None
            if nrm == (1, 0):
                ax = [json.loads(line) for line in open(ROOT / "data/closure/orient_G-5.5.jsonl")]
                ax = [x for x in ax if x["normal"] == [1, 0] and abs(x["Lambda"] - lam) < 1e-3]
                o = ax[0] if ax else o
            d["Jhat"] = float(o["K"] * (rho0[L4] - o["rho_star"]))
            static = [x for x in LM[L4]["rows"] if tuple(x["normal"]) == nrm][0]
            d["M_static"] = static["M"]
            d["M"] = static["M"] + d["Jhat"] * d["dMdJ"]
            rows.append(d)
            print(f"Lambda {lam} {nrm}: M0(fan slab) {d['M0']:+.5e} M0(slab) {static['M']:+.5e}  dM/dJ {d['dMdJ']:+.4f}  "
                  f"J {d['Jhat']:+.2e}  M {d['M']:+.5e}  err {d['err']:.0e} Pnn var {d['pnn_var']:.0e} curv {d['curv']:+.1e}", flush=True)
        rows.sort(key=lambda x: x["theta"])
        th = np.array([x["theta"] for x in rows])
        M4s = lm.amp4(th, np.array([x["M_static"] for x in rows]))
        M4 = lm.amp4(th, np.array([x["M"] for x in rows]))
        print(f"Lambda {lam}: M4 static {M4s:+.4e}, with flux {M4:+.4e};  A_res predicted {-M4s / 0.059:+.4f} -> {-M4 / 0.059:+.4f}")
        res.append(dict(Lambda=lam, rows=rows, M4_static=M4s, M4=M4, A_res_static=-M4s / 0.059, A_res=-M4 / 0.059))
    out = ROOT / f"data/closure/flux_moment_{'_'.join(sys.argv[1:])}.json"
    old = json.load(open(out)) if out.exists() else []
    old = [o for o in old if all(abs(o["Lambda"] - r["Lambda"]) > 1e-9 for r in res)] + res
    json.dump(old, open(out, "w"), indent=1)
