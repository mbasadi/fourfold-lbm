"""Bubble runs (vapour inside, G = -5.5, TRT tau+ = 1, boxes 160 (R0 20) and 210 (R0 30), two initial radii 0.5 apart):
a4 R, Stokes fluxes inside/outside, liquid pressure, identity residual (layer term), predictions. -> data/closure/bubble_summary.json"""
import os

import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory")); sys.path.insert(0, str(ROOT / "analysis"))
import an, drop_diagnostics as dd, interface_stress as ist  # noqa: E402
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles
orig = an.measure
dd.an.measure = lambda rho, *a, **k: orig(rho.max() + rho.min() - rho, *a, **k)
NU, SIG = 1 / 6, 0.059
files = {(0.25, 20): ["bub_L160_R20_k0_0.25.bin", "bub_L160_R20_k1_0.25.bin"], (0.25, 30): ["bub_L210_R30_k0_0.25.bin", "bub_L210_R30_k1_0.25.bin.150000"],
         (0.125, 20): ["bub_L160_R20_k0_0.125.bin", "bub_L160_R20_k1_0.125.bin"], (0.125, 30): ["bub_L210_R30_k0_0.125.bin", "bub_L210_R30_k1_0.125.bin"]}
pred = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/bubble_predict.json"))}
out = []
for (lam, R0), fl in files.items():
    rows = []
    for fn in fl:
        f = f"{WORK}/bub/" + fn; L = int(fn.split("_L")[1].split("_")[0])
        m, t = dd.analyse(f, L, -5.5); R = m["Req"]; r, rho, p4, jr4, ut4 = t[:, 0], t[:, 1], t[:, 3], t[:, 4], t[:, 5]
        res = {}
        for name, sel, pw in (("in", (r >= 4) & (r <= R - 5), (4, 6)), ("out", (r >= R + 5) & (r <= R + 14), (-4, -2))):
            c, rel = ist.fit_phase(r[sel], jr4[sel] / rho[sel], ut4[sel], pw); rb = rho[sel].mean(); mu = rb * NU
            res[name] = dict(m=rb * ist.at(c, pw, R, mu, 0), V=ist.at(c, pw, R, mu, 1))
        sel = (r >= R + 6) & (r <= R + 40); cv = np.linalg.lstsq(r[sel, None] ** -4.0, p4[sel], rcond=None)[0][0]
        mavg = (res["in"]["m"] + res["out"]["m"]) / 2
        rows.append(dict(R=R, a4R=m["a4"] * R, m_in=res["in"]["m"], m_out=res["out"]["m"], V_in=res["in"]["V"], V_out=res["out"]["V"],
                         Rp4_liq=cv * R**-3, Rm=R * mavg, layer=m["a4"] * R + NU * R * mavg / SIG))
    mean = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    mean.update(Lambda=lam, R0=R0, n=len(rows), layer_pred=-(pred[round(lam, 4)]["A_inf_bubble"] + NU * 0) if False else None)
    out.append(mean)
    print(f"Lambda {lam} R {mean['R']:.1f}: a4R {mean['a4R']:+.4f}  R m {mean['Rm']:+.4f} (in {mean['m_in']:+.2e}, out {mean['m_out']:+.2e})  "
          f"V_liq {mean['V_out']:+.5f} slip {mean['V_in'] - mean['V_out']:+.4f}  R p4,l {mean['Rp4_liq']:+.5f}  layer a4R + nu R m/sigma {mean['layer']:+.4f}")
json.dump(out, open(ROOT / "data/closure/bubble_summary.json", "w"), indent=1)
