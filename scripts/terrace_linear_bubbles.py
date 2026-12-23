"""Linear terrace theory for bubbles (per offset, data/closure/per_offset_bubbles.json). Mirror x -> -x maps each axis
terrace of a bubble (liquid outside) to a liquid-on-the-low-side terrace at offset sigma0 = frac(-(R_ax +- c)), with rows
at sigma(y) = sigma0 + y^2/(2R) (opposite chirp). Outward flux = -J_lv, so
   dm_out = +(8 q K_ax / (pi sqrt R)) sum_m Re[g_m e^{2 pi i m sigma0 + i pi/4}] / sqrt m   (averaged over the 4 terraces)."""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
P = json.load(open(D / "per_offset_bubbles.json")); band = json.load(open(D / "axis_band.json"))
gm = [complex(*x) for x in band["g"]]; qK = -0.5078
def term(s0, R):
    return (8 * qK / (np.pi * np.sqrt(R))) * sum((gm[m] * np.exp(2j * np.pi * m * s0 + 1j * np.pi / 4)).real / np.sqrt(m) for m in range(1, 9))
def dm(c, R, a4R):
    Rax = R + a4R
    return np.mean([term((-(Rax + sg * c[i])) % 1, R) for i in (0, 1) for sg in (1, -1)])
out = []; A = {"in": [], "out": []}; Pp = []
for lam in (0.125, 0.1667, 0.25, 0.35):
    for Rt in (20, 30, 40, 60):
        rows = sorted([x for x in P if x["Lambda"] == lam and x["Rt"] == Rt], key=lambda x: x["k"])
        pr = np.array([dm((x["cx"], x["cy"]), x["R"], x["a4R"]) for x in rows])
        mi = np.array([x["m_in"] for x in rows]); mo = np.array([x["m_out"] for x in rows])
        cen = "".join("N" if abs(x["cx"]) < 0.02 and abs(x["cy"]) < 0.02 else ("P" if abs(abs(x["cx"]) - .5) < .02 and abs(abs(x["cy"]) - .5) < .02 else "?") for x in rows)
        A["in"] += list(mi - mi.mean()); A["out"] += list(mo - mo.mean()); Pp += list(pr - pr.mean())
        print(f"Lambda {lam:.4f} R {Rt}: {cen} | m_out-mean {np.round((mo - mo.mean()) * 1e4, 2)} m_in-mean {np.round((mi - mi.mean()) * 1e4, 2)}"
              f" | theory {np.round((pr - pr.mean()) * 1e4, 2)} (k-avg {pr.mean() * 1e4:+.3f}) e-4")
        out.append(dict(Lambda=lam, Rt=Rt, R=[x["R"] for x in rows], centres=cen, m_in=mi.tolist(), m_out=mo.tolist(), pred=pr.tolist(), pred_mean=float(pr.mean())))
Pp = np.array(Pp)
for s in ("out", "in"):
    m = np.array(A[s])
    print(f"bubble {s}: slope meas/theory {(m @ Pp) / (Pp @ Pp):.3f}, corr {np.corrcoef(m, Pp)[0, 1]:.3f}, rms meas {m.std() * 1e4:.3f}e-4, rms theory {Pp.std() * 1e4:.3f}e-4,"
          f" rms meas-theory {(m - Pp).std() * 1e4:.3f}e-4")
json.dump(out, open(D / "terrace_linear_bubbles.json", "w"), indent=1)
