"""Linear terrace theory against the per-offset drops (data/closure/per_offset.json, centres.json).
Near an axis the rows cross the interface at offsets s(y) = s0 - y^2/(2R). Each row's long-wavelength response is
that of a static axis interface at offset s, flux K_ax (rho_l - rho*(s)); the window-integrated (k = 0) flux needs only
this uniform response, so to first order in the band g(s) (theory/axis_band.py), per terrace
   dm4 = -(8 q K_ax / (pi sqrt R)) sum_m Re[g_m e^{2 pi i m s0 - i pi/4}] / sqrt m ,   q K_ax = -0.5078 (all Lambda),
averaged over the four axis terraces, s0 = frac(+-c + R_ax), R_ax = R_eq (1 + a4). No free parameter.
Drops sit either on a node or on a plaquette centre (c = +-1/2), which shifts s0 by 1/2."""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
P = json.load(open(D / "per_offset.json")); C = json.load(open(D / "centres.json")); band = json.load(open(D / "axis_band.json"))
gm = [complex(*x) for x in band["g"]]
qK = -0.5078
def term(s0, R):
    return -(8 * qK / (np.pi * np.sqrt(R))) * sum((gm[m] * np.exp(2j * np.pi * m * s0 - 1j * np.pi / 4)).real / np.sqrt(m) for m in range(1, 9))
def dm(c, R, a4R):
    Rax = R + a4R
    return np.mean([term((sg * c[i] + Rax) % 1, R) for i in (0, 1) for sg in (1, -1)])
out = []; allm, allp, alln = [], [], []
for lam in (0.125, 0.1667, 0.25, 0.35):
    for Rt in (20, 30, 40, 60):
        rows = sorted([x for x in P if x["Lambda"] == lam and x["Rt"] == Rt], key=lambda x: x["k"])
        cs = sorted([x for x in C if x["Lambda"] == lam and x["Rt"] == Rt], key=lambda x: x["k"])
        R = np.array([x["R"] for x in rows]); m = np.array([(x["m_l"] + x["m_v"]) / 2 for x in rows])
        pr = np.array([dm((c["cx"], c["cy"]), x["R"], c["a4R"]) for x, c in zip(rows, cs)])
        pn = np.array([dm((0.0, 0.0), x["R"], c["a4R"]) for x, c in zip(rows, cs)])   # as if all node-centred
        allm += list(m - m.mean()); allp += list(pr - pr.mean()); alln += list(pn - pn.mean())
        cen = "".join("N" if abs(c["cx"]) < 0.05 and abs(c["cy"]) < 0.05 else ("P" if abs(abs(c["cx"]) - .5) < .05 and abs(abs(c["cy"]) - .5) < .05 else "?") for c in cs)
        print(f"Lambda {lam:.4f} R {Rt}: centres {cen} | m - mean {np.round((m - m.mean()) * 1e4, 2)} | theory {np.round((pr - pr.mean()) * 1e4, 2)} e-4"
              f" | k-average of theory {pr.mean() * 1e4:+.3f}e-4")
        out.append(dict(Lambda=lam, Rt=Rt, R=R.tolist(), centres=cen, m=m.tolist(), pred=pr.tolist(), pred_mean=float(pr.mean())))
allm, allp, alln = map(np.array, (allm, allp, alln))
for tag, p in (("actual centres", allp), ("all node-centred", alln)):
    print(f"{tag}: slope meas/theory {(allm @ p) / (p @ p):.3f}, correlation {np.corrcoef(allm, p)[0, 1]:.3f}, rms meas {allm.std() * 1e4:.3f}e-4,"
          f" rms theory {p.std() * 1e4:.3f}e-4, rms meas - theory {(allm - p).std() * 1e4:.3f}e-4")
json.dump(out, open(D / "terrace_linear.json", "w"), indent=1)
