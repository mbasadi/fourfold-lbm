"""Cache the mode-4 ring profiles (theory/drop_diagnostics.analyse) of drops ($FOURFOLD_WORK/ob) and bubbles ($FOURFOLD_WORK/bubaws) to
$FOURFOLD_WORK/prof/<name>.npz so that window studies need no re-analysis."""
import os

import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory")); sys.path.insert(0, str(ROOT / "analysis"))
import an, drop_diagnostics as dd  # noqa: E402
WORK = os.environ.get("FOURFOLD_WORK", "work")  # raw fields and cached profiles
orig = an.measure
kind = sys.argv[1]
for lam in ("0.125", "0.1667", "0.25", "0.35"):
    for Rt in (20, 30, 40, 60):
        for k in range(4):
            if kind == "bub":
                dd.an.measure = lambda rho, *a, **kw: orig(rho.max() + rho.min() - rho, *a, **kw)
                f = f"{WORK}/bubaws/bub_L{8 * Rt}_R{Rt}_k{k}_{lam}.bin"
            else:
                dd.an.measure = orig
                f = f"{WORK}/ob/ob_L{8 * Rt}_R{Rt}_k{k}_{lam}.bin"
            m, t = dd.analyse(f, 8 * Rt, -5.5)
            np.savez(f"{WORK}/prof/{kind}_{lam}_{Rt}_{k}.npz", t=t, R=m["Req"], a4=m["a4"])
            print(kind, lam, Rt, k, flush=True)
