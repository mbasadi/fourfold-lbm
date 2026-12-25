"""Drops with four force stencils against the prediction from flat interfaces: "6", "8" (Sbragaglia et al. 2007) and "6p", "8p" (Lulli et al.,
PRE 103, 063309, Table II; same axis-normal interface, fourth-order isotropic pressure tensor). Runs: scripts/symmetric_jobs.py (stencil*), tau+ = 4,
eight initial radii an eighth apart for R <= 60 and four for R = 90, G = -5.5. B and the flux: intercepts of fits of third degree in 1/R through the
means over the radii. Errors: sampling (half the difference between the two interleaved sets of four; for R = 90 the value at R = 60), truncation (without the smallest radius), box (0.10e-4 for boxes 6R).
stencil_drops.py [DIR] -> data/closure/stencil_drops.json (without DIR: refits the stored runs)"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "analysis"), str(ROOT / "theory")]
OUT, NU, F = ROOT / "data/closure/stencil_drops.json", 1 / 6, 3.5 / 3 / (1 / 6)


def measure(f):
    from interface_stress import conditions
    st, lam, R, k = re.match(r"stencil(\w+)_G-5.5_L([\d.]+)_R(\d+)_k(\d)", f.stem).groups()
    N = round((f.stat().st_size / 40) ** 0.5)
    c = conditions(str(f), N, taup=4.0, win=(5, int(0.6 * int(R))), G=-5.5)
    from an import load
    return dict(stencil=st, Lambda=float(lam), Rt=int(R), k=int(k), box=N, R=c["R"], a4=c["a4_eq"], m=(c["m_l"] + c["m_v"]) / 2 * F, u_max=float(np.hypot(*load(str(f), N)[1:3]).max()))


if __name__ == "__main__":
    runs = json.load(open(OUT))["runs"] if OUT.exists() else []
    if len(sys.argv) > 1:
        have = {(r["stencil"], r["Lambda"], r["Rt"], r["k"]) for r in runs}
        fs = [f for f in sorted(Path(sys.argv[1]).glob("stencil*.bin"))]
        fs = [f for f in fs if (lambda m: (m[1], float(m[2]), int(m[3]), int(m[4])) not in have)(re.match(r"stencil(\w+)_G-5.5_L([\d.]+)_R(\d+)_k(\d)", f.stem))]
        with ProcessPoolExecutor(2) as ex:
            runs += list(ex.map(measure, fs))
    pred = {(p["stencil"], p["Lambda"]): p for p in json.load(open(ROOT / "data/closure/stencil_flux.json"))}
    fits = []
    for lam in (0.125, 0.25):
        for st in ("6", "6p", "8", "8p"):
            v = [r for r in runs if r["stencil"] == st and r["Lambda"] == lam]
            Rs = sorted({r["Rt"] for r in v})
            G = {R: sorted([r for r in v if r["Rt"] == R], key=lambda r: r["k"]) for R in Rs}
            p = pred[(st, lam)]
            o = dict(stencil=st, Lambda=lam, R=[float(np.mean([r["R"] for r in G[R]])) for R in Rs], B_pred=p["B"], m_pred=p["m4"], sigma=p["sigma"], u_max=[max(r["u_max"] for r in G[R]) for R in Rs])
            x = 1 / np.array(o["R"])
            for key, fun in (("B", lambda r: r["a4"]), ("m", lambda r: r["m"]), ("identity", lambda r: r["a4"] + NU * r["m"] / p["sigma"])):
                y = np.array([np.mean([fun(r) for r in G[R]]) for R in Rs])
                se = np.array([abs(np.mean([fun(r) for r in G[R] if r["k"] < 4]) - np.mean([fun(r) for r in G[R] if r["k"] > 3])) / 2 if len(G[R]) == 8 else np.nan for R in Rs])
                se = np.where(np.isnan(se), se[np.isfinite(se)][-1], se)
                w = [np.linalg.pinv(np.vander(z, 4, increasing=True))[0] for z in (x, x[1:])]
                box = 0.10e-4 * abs(w[0][np.array(Rs) >= 90].sum()) * (p["sigma"] / NU if key == "m" else 1) * (key != "identity")
                e = [float(np.sqrt((w[0] ** 2 * se**2).sum())), float(abs(w[1] @ y[1:] - w[0] @ y)), float(box)]
                o[key] = dict(y=y.tolist(), se=se.tolist(), limit=float(w[0] @ y), err=e, total=float(np.sqrt(np.sum(np.square(e)))))
            fits.append(o)
            print(f"{st:3s} Lambda {lam:5.3f}: B (1e-4) drops {o['B']['limit'] * 1e4:+6.2f}({o['B']['total'] * 1e4:.2f}) [samp, trunc, box {np.round(np.array(o['B']['err']) * 1e4, 2)}], predicted {p['B'] * 1e4:+6.2f}; flux {o['m']['limit'] * 1e4:+.2f}({o['m']['total'] * 1e4:.2f}), predicted {p['m4'] * 1e4:+.2f}; "
                  f"identity {o['identity']['limit'] * 1e4:+.2f}({o['identity']['total'] * 1e4:.2f}); a4 (1e-4) at R = {Rs}: {np.round(np.array(o['B']['y']) * 1e4, 1)}; u_max {o['u_max'][-1]:.1e}; runs {len(v)}")
    json.dump(dict(runs=runs, fits=fits), open(OUT, "w"), indent=1)
