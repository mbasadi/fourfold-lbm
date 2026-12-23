"""Per-offset (k = 0..3) drop quantities for the terrace analysis: R_eq, m_l, m_v, R P4_l, and the lattice offsets of
the axis terrace s_a = frac(R_eq) and diagonal terrace s_d = frac(sqrt2 R_eq) (drop centred on a node).
Usage: per_offset.py DIR -> data/closure/per_offset.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory"))
from drop_diagnostics import analyse  # noqa: E402
from interface_stress import conditions  # noqa: E402
G = -5.5
d = Path(sys.argv[1]); out = []
for lam in ("0.125", "0.1667", "0.25", "0.35"):
    for Rt in (20, 30, 40, 60):
        for k in range(4):
            f = str(d / f"ob_L{8 * Rt}_R{Rt}_k{k}_{lam}.bin")
            m, t = analyse(f, 8 * Rt, G); R = m["Req"]; r, p4 = t[:, 0], t[:, 3]
            liq = (r >= 4) & (r <= R - 6)
            cl = np.linalg.lstsq(r[liq, None] ** 4, p4[liq], rcond=None)[0][0]
            st = conditions(f, 8 * Rt)
            o = dict(Lambda=float(lam), Rt=Rt, k=k, R=R, RP4l=cl * R**5, m_l=st["m_l"], m_v=st["m_v"],
                     s_a=R % 1, s_d=(np.sqrt(2) * R) % 1)
            out.append(o); print(o, flush=True)
json.dump(out, open(Path(__file__).resolve().parents[1] / "data/closure/per_offset.json", "w"), indent=1)
