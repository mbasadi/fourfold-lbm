import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
import steady_check as sc


def steady_fields(tmp, slab, tp, lam, steps="30000", L=32):
    out = tmp / f"s{slab}.bin"
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "SLAB": str(slab),
        "TRT_LAMBDA": str(lam),
    }
    subprocess.run(
        [
            str(ROOT / "solver" / "sc2d"),
            str(L),
            str(L / 4),
            str(L / 2),
            str(L / 2),
            steps,
            str(out),
            str(tp),
        ],
        check=True,
        env=env,
    )
    return np.fromfile(out).reshape(5, L, L)


def test_closed_form_holds_on_diagonal_slab_with_flow(tmp_path):
    a = steady_fields(tmp_path, 2, 1.0, 0.1)
    r = sc.residuals(*a, 1.0, 0.1)
    assert r["scale_J"] > 1e-3  # the diagonal slab is not at rest
    assert r["momentum"] < 1e-10 and r["mass"] < 1e-10


def test_axis_slab_is_at_rest(tmp_path):
    a = steady_fields(tmp_path, 1, 0.8, 0.09, steps="80000")
    assert np.hypot(a[1], a[2]).max() < 1e-10


def test_flat1d_solver_reproduces_lbm_slab(tmp_path):
    from flat1d import Flat

    L, lam, tp = 32, 0.1, 2.0
    a = steady_fields(tmp_path, 2, tp, lam, steps="80000", L=L)
    y, x = np.mgrid[0:L, 0:L]
    n = (x + y) % L
    rn = np.array([a[0][n == k].mean() for k in range(L)])
    un = np.array([((a[1] + a[2]) / 2)[n == k].mean() for k in range(L)])
    fl = Flat((1, 1), L, lam, q=lam / (tp - 0.5))
    r, J, res = fl.solve(r0=rn.copy())
    assert res < 1e-12
    assert np.abs(r - rn).max() < 1e-9
    assert np.abs(fl.q * J[0] / r - un).max() < 1e-9
