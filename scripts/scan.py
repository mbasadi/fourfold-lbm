import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import an
import numpy as np

L = int(sys.argv[1])
taus = [float(t) for t in sys.argv[2].split(",")]
Rs = [float(r) for r in sys.argv[3].split(",")]
steps = sys.argv[4]
env_extra = dict(a.split("=") for a in sys.argv[5:])
for tau in taus:
    out = []
    for R in Rs:
        name = tempfile.gettempdir() + "/tau.bin"
        subprocess.run(
            [
                str(HERE.parent / "solver" / "sc2d"),
                str(L),
                str(R),
                str(L / 2),
                str(L / 2),
                steps,
                name,
                str(tau),
            ],
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1", **env_extra},
        )
        a = an.load(name, L)
        o = an.measure(a[0])
        out.append(
            (o["Req"], o["a4"] * o["Req"], np.hypot(a[1], a[2]).max(), o["rout"])
        )
    out = np.array(out)
    R = out[:, 0]
    y = out[:, 1]
    X = np.column_stack([np.ones_like(R), np.cos(2 * np.pi * R), np.sin(2 * np.pi * R)])
    co = np.linalg.lstsq(X, y, rcond=None)[0]
    print(
        f"tau={tau}: R={np.round(R, 3)} a4R={np.round(y, 4)} mean_fit={co[0]:.4f} amp={np.hypot(co[1], co[2]):.4f} phase={np.degrees(np.arctan2(co[2], co[1])):.0f} umax={out[:, 2].mean():.4f} rho_v={out[:, 3].mean():.5f}",
        flush=True,
    )
