"""Flat slabs (SLAB=1 axis-normal, SLAB=2 diagonal) versus relaxation: vapor and liquid plateaus,
peak normal flow, and its Lambda scaling. Usage: slabscan.py L steps tau[,tau...] [TRT_LAMBDA=x]"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

EXE = Path(__file__).resolve().parents[1] / "solver" / "sc2d"
L, steps = int(sys.argv[1]), sys.argv[2]
taus = [float(t) for t in sys.argv[3].split(",")]
extra = dict(a.split("=") for a in sys.argv[4:])
for tau in taus:
    for slab in (1, 2):
        out = Path(tempfile.gettempdir()) / f"slab{slab}.bin"
        env = {**os.environ, "OMP_NUM_THREADS": "2", "SLAB": str(slab), **extra}
        subprocess.run(
            [
                str(EXE),
                str(L),
                str(L / 4),
                str(L / 2),
                str(L / 2),
                steps,
                str(out),
                str(tau),
            ],
            check=True,
            env=env,
        )
        r, ux, uy = np.fromfile(out).reshape(5, L, L)[:3]
        un = (ux + uy) / np.sqrt(2) if slab == 2 else ux
        lam = extra.get("TRT_LAMBDA", f"{(tau - 0.5) ** 2:.4f}")
        print(
            f"tau+={tau} Lambda={lam} slab={'axis' if slab == 1 else 'diag'}: rho_v={r.min():.6f} rho_l={r.max():.6f} max|u_n|={np.abs(un).max():.3e}",
            flush=True,
        )
