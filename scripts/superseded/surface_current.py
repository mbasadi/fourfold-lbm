"""Intrinsic tangential mass current of flat interfaces (theory/flat1d.py, periodic slab, zero mean
momentum): Q(theta) = q * integral of J_t across one interface, with J_t along the counter-clockwise
tangent of the outward normal (a, b). Zero on axes and diagonals by symmetry. Fourfold harmonics
Q(theta) = Q1 sin 4theta + Q2 sin 8theta are fitted. On a drop of radius R, mass conservation in the
interface layer then requires m_l - m_v = (4 Q1 / R) cos 4theta at leading order.
Usage: surface_current.py Lambda [Lambda ...]  (tau+ = 1, q = 2 Lambda)."""
import os

import json, sys
import numpy as np
from flat1d import Flat
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles

ORIENT = [(4, 1), (3, 1), (2, 1), (3, 2), (4, 3)]
res = []
for lam in map(float, sys.argv[1:]):
    th, Q = [], []
    for a, b in ORIENT:
        k = np.hypot(a, b)
        fl = Flat((a, b), int(round(32 * k)) * 2, lam)
        r, J, err = fl.solve()
        tt = np.array([-b, a]) / k
        Jt = tt @ J
        right = np.arange(fl.n) >= fl.n // 2
        Q.append(2 * lam * Jt[right].sum() / k)
        th.append(np.arctan2(b, a))
    th, Q = np.array(th), np.array(Q)
    X = np.column_stack([np.sin(4 * th), np.sin(8 * th)])
    c = np.linalg.lstsq(X, Q, rcond=None)[0]
    res.append(dict(Lambda=lam, theta=th.tolist(), Q=Q.tolist(), Q1=c[0], Q2=c[1]))
    print(f"Lambda={lam:.4f} Q1={c[0]:+.3e} Q2={c[1]:+.3e}  Q(theta)=" + " ".join(f"{x:+.2e}" for x in Q), flush=True)
json.dump(res, open(f"{WORK}/diag/surface_current.json", "w"), indent=1)
