"""The solver on 1/48 of the box reaches the steady state of the full solver."""
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RHO = ("2.2469301651685667", "0.055759661281720184")


def test_same_steady_state(tmp_path):
    a, b, L = tmp_path / "a.bin", tmp_path / "b.bin", 32
    env = dict(os.environ, TRT_LAMBDA="0.2", WIDTH="1.426543402900901", CHECK="500")
    subprocess.run([ROOT / "solver/sc3d", *"32 32 8.3 16 16 16 6000".split(), a, "1.0", "-5.5", "2.853086805802012", *RHO], check=True, env=env)
    subprocess.run([ROOT / "solver/sc3d_sym", "32", "8.3", "20000", "1e-13", b, "1.0", "0.2", "-5.5", *RHO], check=True, env=env)
    k = (np.arange(L // 2 + 1) + L // 2) % L
    full, octant = np.fromfile(a).reshape(7, L, L, L), np.fromfile(b).reshape(4, L // 2 + 1, L // 2 + 1, L // 2 + 1)
    for q in range(4):
        assert np.abs(full[q][np.ix_(k, k, k)] - octant[q]).max() < 1e-9
