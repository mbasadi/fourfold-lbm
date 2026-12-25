"""Drop centres (relative to the box-centre node) of the bigbox2 drops: drops migrate between node-centred and
plaquette-centred positions, which shifts the lattice offsets of the axis terraces. -> data/closure/centres.json"""
import os

import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import an  # noqa: E402
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles
out = []
for lam in ("0.125", "0.1667", "0.25", "0.35"):
    for Rt in (20, 30, 40, 60):
        for k in range(4):
            L = 8 * Rt; a = an.load(f"{WORK}/ob/ob_L{L}_R{Rt}_k{k}_{lam}.bin", L); o = an.measure(a[0])
            c = np.array(o["centre"]) - L / 2
            out.append(dict(Lambda=float(lam), Rt=Rt, k=k, cy=float(c[0]), cx=float(c[1]), Req=o["Req"], a4R=o["a4"] * o["Req"]))
            print(out[-1], flush=True)
json.dump(out, open(Path(__file__).resolve().parents[1] / "data/closure/centres.json", "w"), indent=1)
