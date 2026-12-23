"""Band of steady flat-interface states for each orientation and Lambda.

The interface position is moved continuously by changing the mass of the periodic 1D slab
(continuation from the previous solution). The vapor plateau of each steady state is recorded.
Output: theory/../data/bands.json
"""

import json
import sys
from pathlib import Path

import numpy as np
from flat1d import RHO_L, RHO_V, Flat


def band(normal, lam, n, steps=48, q=None):
    fl = Flat(normal, n, lam, q)
    r, J, res = fl.solve()
    m0 = r.sum()
    dm = 2 * (RHO_L - RHO_V)  # mass to move both interfaces by one unit of n
    out = []
    for t in np.linspace(0, 1, steps + 1):
        r, J, res = fl.solve(r0=r, J0=J, mass=m0 + t * dm)
        if res > 1e-10:
            out.append({"t": t, "ok": False})
            continue
        out.append(
            {
                "t": float(t),
                "ok": True,
                "rho_v": float(r.min()),
                "rho_l": float(r.max()),
                "Jmax": float(np.abs(J).max()),
            }
        )
    return out


if __name__ == "__main__":
    lams = (
        [float(x) for x in sys.argv[1].split(",")]
        if len(sys.argv) > 1
        else [0.0625, 0.1, 0.16, 0.25, 0.5625, 2.25]
    )
    res = {}
    for normal, n in (((1, 0), 64), ((1, 1), 64), ((2, 1), 128)):
        for lam in lams:
            b = band(normal, lam, n)
            v = [p["rho_v"] for p in b if p["ok"]]
            fails = sum(not p["ok"] for p in b)
            res[f"{normal[0]}{normal[1]}_{lam}"] = b
            print(
                f"normal={normal} Lambda={lam}: rho_v band [{min(v):.5f}, {max(v):.5f}] width {max(v) - min(v):.5f}  failures {fails}",
                flush=True,
            )
    Path(__file__).resolve().parents[1].joinpath("data", "bands.json").write_text(
        json.dumps(res, indent=1)
    )
