"""The free full-box solver keeps the steady state of the drop held by symmetry (no noise) and conserves mass and momentum."""
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_free_solver_keeps_the_held_state(tmp_path):
    L = 64
    env = dict(os.environ, OMP_NUM_THREADS="1")
    held, free, pops = (str(tmp_path / x) for x in ("held.bin", "free.bin", "pops.bin"))
    par = ["1.0", "0.125", "-5.5"]
    subprocess.run([str(ROOT / "solver/sc2d_sym"), str(L), "13.3", "0", "100000", "1e-12", held, *par, "2.2712", "0.0731"], check=True, stdout=subprocess.DEVNULL, env=dict(env, POPS=pops, STENCIL="0.19047619047619047 0.08888888888888889 0.016666666666666666 0.006349206349206349 0.0001984126984126984"))
    subprocess.run([str(ROOT / "solver/sc2d_free"), str(L), pops, "0", "1", "10000", "1e-13", free, *par], check=True, stdout=subprocess.DEVNULL, env=dict(env, STENCIL="0.19047619047619047 0.08888888888888889 0.016666666666666666 0.006349206349206349 0.0001984126984126984"))
    a, b = (np.fromfile(f).reshape(5, L, L) for f in (held, free))
    assert np.abs(a - b).max() < 1e-9
    assert abs(a[0].sum() - b[0].sum()) < 1e-8
    assert np.abs([(b[0] * b[i]).sum() for i in (1, 2)]).max() < 1e-10
