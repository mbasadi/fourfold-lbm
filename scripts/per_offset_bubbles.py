"""Per-offset bubbles (AWS set in DIR): centre, R_eq, a4 R, Stokes-fit fluxes m_in (vapour) and m_out (liquid), as in
scripts/bubbles_aws_analyze.py but without averaging over k. -> data/closure/per_offset_bubbles.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory")); sys.path.insert(0, str(ROOT / "analysis"))
import an, drop_diagnostics as dd, interface_stress as ist  # noqa: E402
orig = an.measure
dd.an.measure = lambda rho, *a, **k: orig(rho.max() + rho.min() - rho, *a, **k)
NU = 1 / 6
D = Path(sys.argv[1]); out = []
for lam in ("0.125", "0.1667", "0.25", "0.35"):
    for Rt in (20, 30, 40, 60):
        for k in range(4):
            f = D / f"bub_L{8 * Rt}_R{Rt}_k{k}_{lam}.bin"; L = 8 * Rt
            a = an.load(str(f), L); rho = a[0]; o = orig(rho.max() + rho.min() - rho); c = np.array(o["centre"]) - L / 2
            m, t = dd.analyse(str(f), L, -5.5); R = m["Req"]; r, rh, jr4, ut4 = t[:, 0], t[:, 1], t[:, 4], t[:, 5]
            res = {}
            for name, sel, pw in (("in", (r >= 4) & (r <= R - 5), (4, 6)), ("out", (r >= R + 5) & (r <= R + 14), (-4, -2))):
                cc, rel = ist.fit_phase(r[sel], jr4[sel] / rh[sel], ut4[sel], pw); rb = rh[sel].mean()
                res[name] = rb * ist.at(cc, pw, R, rb * NU, 0)
            x = dict(Lambda=float(lam), Rt=Rt, k=k, cy=float(c[0]), cx=float(c[1]), R=R, a4R=m["a4"] * R, m_in=res["in"], m_out=res["out"])
            out.append(x); print(x, flush=True)
json.dump(out, open(ROOT / "data/closure/per_offset_bubbles.json", "w"), indent=1)
