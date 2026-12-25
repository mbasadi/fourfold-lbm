"""Laplace law of the large drops and bubbles (cached ring profiles $FOURFOLD_WORK/prof): R (p_in - p_out) from the EOS pressure of
the bulk rings, offset-averaged, fitted as sigma_inf + c/R, against the virial tension of flat interfaces.
-> data/closure/laplace_large.json"""
import os

import json
from pathlib import Path
import numpy as np
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles
out = []
for kind in ("ob", "bub"):
    for lam in ("0.125", "0.1667", "0.25", "0.35"):
        Rs, D = [], []
        for Rt in (20, 30, 40, 60):
            v = []
            for k in range(4):
                z = np.load(f"{WORK}/prof/{kind}_{lam}_{Rt}_{k}.npz"); t = z["t"]; R = float(z["R"]); r, p = t[:, 0], t[:, 2]
                pin = p[(r >= 3) & (r <= R - 8)].mean(); pout = p[(r >= R + 8) & (r <= R + 25)].mean()
                v.append((R, R * (pin - pout)))
            v = np.mean(v, axis=0); Rs.append(v[0]); D.append(v[1])
        Rs, D = np.array(Rs), np.array(D); f = np.polyfit(1 / Rs, D, 1); f2 = np.polyfit(1 / Rs, D, 2)
        out.append(dict(kind=kind, Lambda=float(lam), R=Rs.tolist(), RDp=D.tolist(), sigma_inf=f[1], slope=f[0], sigma_inf_quad=f2[-1]))
        print(f"{kind:3s} Lambda {lam}: R dp {np.round(D, 5)} -> sigma_inf {f[1]:.5f} (quad {f2[-1]:.5f}), c {f[0]:+.4f}")
json.dump(out, open(Path(__file__).resolve().parents[1] / "data/closure/laplace_large.json", "w"), indent=1)
