"""Compare B predicted from flat interfaces (theory/closure_predict.py) with B measured on drops
(map1 and map2/map3 fits). Prints the table and the per-variant offset; writes a figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parents[1] / "data"
fit = json.load(open(D / "map2/fit_with_map3.json"))
meas = {"G-5.5": {float(k): v for k, v in json.load(open(D / "paper_numbers.json"))["map1"]["B"].items()}}
for var, d in fit.items():
    if isinstance(d, dict):
        meas[var] = {float(k): v["B"] for k, v in d.items() if isinstance(v, dict) and "B" in v}
files = {"G-5.5": "closure_predict_G-5.5.json", "G-5.0": "cp_G-5.0.json", "G-5.8": "cp_G-5.8.json",
         "stencil6": "cp_stencil6.json", "stencil8": "cp_stencil8.json"}
out = {}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for var, f in files.items():
    res = json.load(open(D / "closure" / f))
    rows = []
    for p in res:
        l = p["Lambda"]
        m = [v for k, v in meas[var].items() if abs(k - l) < 1e-3]
        if m:
            rows.append((l, p["B_pred"], m[0]))
    rows = np.array(rows)
    off = float(np.median(rows[:, 2] - rows[:, 1]))
    slope = float(np.polyfit(rows[:, 1], rows[:, 2], 1)[0])
    out[var] = dict(rows=rows.tolist(), median_offset=off, slope=slope)
    print(f"{var:9s} median offset {off:+.2e}  slope meas/pred {slope:.2f}")
    for l, bp, bm in rows:
        print(f"   Lambda {l:.4f}  pred {bp:+.2e}  meas {bm:+.2e}")
    o = np.argsort(rows[:, 0])
    ax[0].plot(rows[o, 0], rows[o, 2], "o-", label=var)
    ax[0].plot(rows[o, 0], rows[o, 1], "--", color=ax[0].lines[-1].get_color())
    ax[1].plot(rows[:, 1], rows[:, 2] - off, "o", label=var)
ax[0].set_xscale("log"); ax[0].set_xlabel(r"$\Lambda$"); ax[0].set_ylabel("B (dots: drops; dashed: flat theory)")
lim = [-4e-3, 8e-3]
ax[1].plot(lim, lim, "k:"); ax[1].set_xlabel(r"$B_{\rm flux}$ predicted"); ax[1].set_ylabel(r"$B - B_s$ measured")
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(D / "closure" / "closure_compare.png", dpi=130)
json.dump(out, open(D / "closure" / "closure_compare.json", "w"), indent=1)
