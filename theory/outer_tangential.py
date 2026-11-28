"""O(1) tangential flow of the large drops at r = R: tangential velocities and shear stresses (sin 4theta
amplitudes) of the outer Stokes fits in each phase, averaged over the four initial radii and extrapolated in 1/R.
Usage: outer_tangential.py DIR  -> data/closure/outer_tangential.json"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from interface_stress import conditions
ROOT = Path(__file__).resolve().parents[1]
per = defaultdict(list)
for f in sorted(Path(sys.argv[1]).glob("ob_L*_R*_k*_*.bin")):
    p = f.stem.split("_"); L, Rn, lam = int(p[1][1:]), int(p[2][1:]), float(p[4])
    c = conditions(str(f), L, sigma=0.059)
    per[(lam, Rn)].append({k: c[k] for k in ("R", "ut_l", "ut_v", "srt_l", "srt_v", "m_l", "m_v", "srr_l", "srr_v")})
out = []
for lam in sorted({k[0] for k in per}):
    rows = []
    for Rn in sorted({k[1] for k in per if k[0] == lam}):
        P = per[(lam, Rn)]; rows.append({k: float(np.mean([x[k] for x in P])) for k in P[0]})
    R = np.array([x["R"] for x in rows]); g = lambda k: np.array([x[k] for x in rows])  # noqa: E731
    res = dict(Lambda=lam, R=R.tolist())
    for k in ("ut_l", "ut_v"):
        s, c0 = np.polyfit(1 / R, g(k), 1); res[k] = g(k).tolist(); res[k + "_inf"] = float(c0); res[k + "_1"] = float(s)
    for k in ("srt_l", "srt_v"):  # shear stresses are O(1/R): R * srt
        y = g(k) * R; s, c0 = np.polyfit(1 / R, y, 1); res["R" + k] = y.tolist(); res["R" + k + "_inf"] = float(c0)
    out.append(res)
    print(f"Lambda {lam}: u_t liquid {np.round(g('ut_l'),5)} -> {res['ut_l_inf']:+.5f}; vapour {np.round(g('ut_v'),5)} -> {res['ut_v_inf']:+.5f}; "
          f"R*shear liquid {res['Rsrt_l_inf']:+.5f} vapour {res['Rsrt_v_inf']:+.5f}", flush=True)
json.dump(out, open(ROOT / "data/closure/outer_tangential.json", "w"), indent=1)
