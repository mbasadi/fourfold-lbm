"""Two ways to obtain the size-independent anisotropy B from the large drops (slow flow), and the zeros of B.
(1) polynomial of third degree in 1/R through all radii (scripts/symmetric_drops.py);
(2) mean over R >= 60 of a4 minus the finite-size part a4^(1)(R) - a4^(1)(infinity) of theory/round_drop.py.
Test of the powers of 1/R: the same fits applied to the theory at the same radii, where the limit is known.
Errors of the zeros: sampling and truncation independent for each Lambda, box error common to all Lambda.
Reads symmetric_drops.json, stencil_drops.json, round_drop.json, closure2_quadrature.json (data/closure). Usage: extraction.py"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "data/closure"
J = lambda f: json.load(open(D / f))  # noqa: E731
BOX = 0.10e-4  # largest change of a4 between boxes of side 6R and 8R at R >= 60
QD, THEORY = J("closure2_quadrature.json"), [q for q in J("round_drop.json") if q["kind"] == "large"]
r2 = lambda v: np.round(np.asarray(v) * 1e4, 2)  # noqa: E731


def cross(L, y):  # linear in ln(Lambda) between the two neighboring values
    i = np.where(np.diff(np.sign(y)))[0]
    return float(L[i[0]] * (L[i[0] + 1] / L[i[0]]) ** (-y[i[0]] / (y[i[0] + 1] - y[i[0]]))) if len(i) else float("nan")


def intercept(x, y, powers):
    return float(np.linalg.lstsq(np.stack([x**p for p in powers], 1), y, rcond=None)[0][0])


def rows():
    fits = {(f"G{f['G']}", round(f["Lambda"], 3)): f for f in J("symmetric_drops.json")["fits"] if f["set"] == "slow"}
    sten = {(f["stencil"], round(f["Lambda"], 3)): f for f in J("stencil_drops.json")["fits"]}
    out = []
    for q in THEORY:
        k = (q["model"], round(q["Lambda"], 3))
        R, a, se = np.array(q["R"]), np.array(q["a4"]), np.array(q["se"])
        t, lim = np.array([o["a4"] for o in q["theory"]]), q["limit"]["a4"][0]
        b, w = a - (t - lim), R > 55
        s = [np.sqrt((se[w] ** 2).sum()) / w.sum(), np.abs(b[w] - b[w].mean()).max(), BOX]
        o = dict(model=k[0], Lambda=q["Lambda"], pred=q["B"], each=b, B_fs=b[w].mean(), parts=s, B_fs_tot=float(np.sqrt(np.sum(np.square(s)))), R=R,
                 half=intercept(1 / R, a, (0, 1, 1.5, 2)) - intercept(1 / R, a, (0, 1, 2, 3)),
                 th_cubic=intercept(1 / R, t, (0, 1, 2, 3)) - lim, th_half=intercept(1 / R, t, (0, 1, 1.5, 2)) - lim)
        if k in fits:
            f = fits[k]
            o.update(B=f["B_cub"], ind=float(np.hypot(f["B_samp"], f["B_trunc"])), box=f["B_box"], tot=f["B_tot"], dpred=f["dB_flux"], m=f["m0_cub"], mt=f["m0_tot"], mp=f["m0_pred"], dmp=f["dB_flux"] * f["sigma"] * 6)
        else:
            f = sten[k]["B"]
            o.update(B=f["limit"], ind=float(np.hypot(*f["err"][:2])), box=f["err"][2], tot=f["total"])
        out.append(o)
    return out


if __name__ == "__main__":
    V = rows()
    main = [o for o in V if o["model"][0] == "G"]
    print("B in 1e-4: flat interfaces, cubic fit, finite-size theory (error); each radius")
    for o in V:
        print(f"{o['model']:6s} {o['Lambda']:.4f} {o['pred'] * 1e4:7.2f} {o['B'] * 1e4:7.2f}({o['tot'] * 1e4:.2f}) {o['B_fs'] * 1e4:7.2f}({o['B_fs_tot'] * 1e4:.2f}) parts {r2(o['parts'])} {r2(o['each'])}")
    for name, v in (("three G", main), ("stencils", [o for o in V if o["model"][0] != "G"])):
        for k in ("B", "B_fs"):
            d = np.array([o[k] - o["pred"] for o in v])
            e = np.array([np.hypot(o["tot" if k == "B" else "B_fs_tot"], o.get("dpred", 0)) for o in v])
            print(f"{name}: {k} - B_flux rms {np.sqrt((d**2).mean()) * 1e4:.3f}, largest {np.abs(d).max() * 1e4:.2f}, mean {d.mean() * 1e4:+.2f}; over total error {np.round(d / e, 1)}")
    print("powers: theory at the radii of the drops, intercept minus known limit: cubic", r2([o["th_cubic"] for o in main]), "\n  (1, x, x^1.5, x^2)", r2([o["th_half"] for o in main]),
          "\n  the same change of basis on the drops", r2([o["half"] for o in main]))
    print("flux over error of the drops", np.round([(o["m"] - o["mp"]) / o["mt"] for o in main], 2), "\n  over total error", np.round([(o["m"] - o["mp"]) / np.hypot(o["mt"], o["dmp"]) for o in main], 2))
    rng = np.random.default_rng(0)
    for G in ("G-5.5", "G-5.0", "G-5.8", "6", "8"):
        v = sorted((o for o in V if o["model"] == G), key=lambda o: o["Lambda"])
        L = np.array([o["Lambda"] for o in v])
        qd = QD[{"6": "stencil6", "8": "stencil8"}.get(G, G)]
        LP, P = np.array([r["Lambda"] for r in qd]), {k: np.array([r["B"][k] for r in qd]) for k in ("linear", "pchip", "spline")}
        z0, zi = cross(LP, P["spline"]), [cross(LP, y) for y in P.values()]
        text = f"zero {G}: flat interfaces {z0:.4f} (interpolations {min(zi):.4f}-{max(zi):.4f})"
        for k, ind, box in (("B", "ind", "box"), ("B_fs", None, None)):
            b = np.array([o[k] for o in v])
            i = np.array([o[ind] if ind else np.hypot(*o["parts"][:2]) for o in v])
            c = v[0][box] if box else BOX
            # difference from the prediction, interpolated in ln Lambda, so that the curvature of B between widely spaced Lambda does not enter
            dev = lambda y: cross(LP, P["spline"] + np.interp(np.log(LP), np.log(L), y - np.array([o["pred"] for o in v])))  # noqa: E731
            z = dev(b)
            sc = np.std([dev(b + i * rng.normal(size=len(b))) for _ in range(2000)])
            cm = (dev(b + c) - dev(b - c)) / 2
            text += f"; {k} {z:.4f} (direct {cross(L, b):.4f}) +- {np.hypot(sc, cm):.4f} (independent {sc:.4f}, box {abs(cm):.4f})"
        print(text)
