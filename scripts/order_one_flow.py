"""Order-one near-interface flow of the node-held drops (G = -5.5) against the flat-interface prediction: liquid tangential
velocity V0, slip s4, tangential stress jump R [Sigma_rt]_4 = 4 T4 and intrinsic tangential current Q1, with
m_l - m_v = 4 Q1/R (all from theory/curved_closed.py; Q1 from its first-order fluxes on the two sides). Each quantity comes from the
Stokes fits of theory/interface_stress.py, averaged over the initial radii, in the limit of slow flow (pairs of tau+ as in
symmetric_drops.py), velocities at nu = 1/6; polynomial of third degree in 1/R through all radii; error: change when R = 20 is
left out. Usage: order_one_flow.py DIR -> data/closure/order_one_flow.json; without DIR, refits the stored values."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "analysis"), str(ROOT / "theory")]
OUT, NU, RADII = ROOT / "data/closure/order_one_flow.json", 1 / 6, (20, 30, 40, 60, 90, 140)


def measure(d, lam, tp, Rt):
    from interface_stress import conditions
    pre = {1: "", 2: "T2_", 4: "T4_"}[tp]
    v = {}
    for k in range(4):
        f = d / f"{pre}G-5.5_L{lam}_R{Rt}_k{k}.bin"
        if f.exists():
            c = conditions(str(f), (6 if Rt >= 90 else 8) * Rt, taup=tp, win=(5, int(0.6 * Rt)), G=-5.5)
            s = (tp - 0.5) / 3 / NU
            v[k] = [c["R"], c["ut_l"] * s, (c["ut_v"] - c["ut_l"]) * s, c["Y"], c["R"] * (c["m_l"] - c["m_v"]) * s / 4]
    return v


if __name__ == "__main__":
    from o1_outer import amp_c, ext_even
    if len(sys.argv) > 1:
        res = {}
        for lam in (0.125, 0.1667, 0.25, 0.35):
            T = []
            for Rt in RADII:
                a, b = measure(Path(sys.argv[1]), lam, 2, Rt), measure(Path(sys.argv[1]), lam, 4 if Rt == 140 else 1, Rt)
                ks = [k for k in a if k in b]
                if not ks:
                    continue
                w = 49 / 40 if Rt == 140 else -1 / 8
                d = w * (np.mean([a[k] for k in ks], 0) - np.mean([b[k] for k in ks], 0))
                d[0] = 0
                T.append((np.mean(list(a.values()), 0) - d).tolist())
            res[str(lam)] = T
            print(lam, "measured", flush=True)
    else:
        res = json.load(open(OUT))["values"]
    fits = []
    for lam, T in res.items():
        T = np.array(T)
        o = json.load(open(ROOT / f"data/closure/curved_closed_{lam}.json"))
        x = 1 / T[:, 0]
        Q1 = 2 * o["Lambda"] * amp_c(ext_even(np.array([r["theta"] for r in o["rows"]]), np.array([r["dJ_l"] - r["dJ_v"] for r in o["rows"]]))) / 4
        for j, (nm, p) in enumerate((("V0", o["V0"]), ("slip", o["s4"]), ("4T4", 4 * o["T4"]), ("Q1", Q1)), 1):
            f = lambda i, n: float(np.polyfit(x[i:], T[i:, j], n)[-1])  # noqa: E731
            r = dict(Lambda=float(lam), quantity=nm, cubic=f(0, 3), trunc=f(1, 3) - f(0, 3), quad=f(0, 2), pred=p, values=T[:, j].tolist())
            fits.append(r)
            print(f"{lam:7s} {nm:5s} cubic {r['cubic']:+.5f} (trunc {r['trunc']:+.5f}) quad {r['quad']:+.5f} | flat {p:+.5f} ratio {r['cubic'] / p:.3f} | {np.round(T[:, j], 5)}")
    json.dump(dict(values=res, fits=fits), open(OUT, "w"), indent=1)
