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


def test_symmetric_solver_matches_full_solver(tmp_path):
    """A plaquette-centred drop (a stable position) reaches the same steady state in both solvers."""
    a, b = tmp_path / "sym.bin", tmp_path / "full.bin"
    par = ["-5.8", "2.449582", "0.031463"]
    subprocess.run([ROOT / "solver/sc2d_sym", "64", "13.3", "1", "100000", "1e-12", a, "1.0", "0.35", *par], check=True)
    subprocess.run([ROOT / "solver/sc2d", "64", "13.3", "31.5", "31.5", "100000", b, "1.0", par[0], "2.8", *par[1:]], check=True,
                   env={**os.environ, "TRT_LAMBDA": "0.35"})
    assert np.abs(np.fromfile(a) - np.fromfile(b)).max() < 1e-10
