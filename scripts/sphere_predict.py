"""Predictions for large spheres (G = -5.5, D3Q19, lattice weights), stored before any of them is run -> data/closure/sphere_predictions.json

c4(R) = c4_first(R) + B_flat - c4_first(inf): first order in the lattice anisotropy for the finite-size part (theory/sphere_drop.py), flat interfaces for B.
Contour at the equimolar radius, as measured on the spheres. Slow flow, average over the position on the lattice, without the effect of the periodic images
(box_shift: estimate for a cubic box of side 5R). No number is adjusted."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
import sphere_drop as s  # noqa: E402

LAM, RAD = (0.1, 0.2, 0.3), (38.0, 40.0, 42.0, 58.0, 60.0, 62.0)


if __name__ == "__main__":
    old = {round(o["Lambda"], 3): o for o in json.load(open(ROOT / "data/closure/sphere_drop.json"))}
    jobs = [(lam, R) for lam in LAM for R in RAD]
    with ProcessPoolExecutor(2) as ex:
        res = dict(zip(jobs, ex.map(s._drop, jobs)))
    out = []
    for lam in LAM:
        o = old[lam]
        shift = o["B_flat"] - o["limit"]["contour"][0]
        out.append(dict(Lambda=lam, B_flat=o["B_flat"], R=RAD, c4=[res[lam, R]["contour"] + shift for R in RAD], box_shift=[s.box(res[lam, R], 5 * R) for R in RAD]))
        print(lam, "B", round(o["B_flat"] * 1e4, 2), "c4", np.round(np.array(out[-1]["c4"]) * 1e4, 2), "box", np.round(np.array(out[-1]["box_shift"]) * 1e4, 3))
    for k, R in enumerate(RAD):
        q = np.polyfit(LAM, [o["c4"][k] for o in out], 2)
        z = [x.real for x in np.roots(q) if 0.1 < x.real < 0.3][0]
        print("R", R, "zero of c4 (parabola through the three values)", round(z, 4))
        for o in out:
            o.setdefault("zero", []).append(float(z))
    json.dump(out, open(ROOT / "data/closure/sphere_predictions.json", "w"), indent=1)
