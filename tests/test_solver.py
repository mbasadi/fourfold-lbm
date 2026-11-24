import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "solver" / "sc2d"


def run(tmp, tau, env=None):
    out = tmp / f"r{tau}.bin"
    subprocess.run(
        [str(EXE), "32", "8.3", "16", "16", "400", str(out), str(tau)],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", **(env or {})},
    )
    return np.fromfile(out)


def test_trt_reduces_to_bgk(tmp_path):
    a = run(tmp_path, 1.0)
    b = run(tmp_path, 1.0, {"TRT_LAMBDA": "0.25"})
    assert np.abs(a - b).max() < 1e-12
