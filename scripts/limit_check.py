"""Limit a4^(1)(infinity) of the finite-size theory without an assumption on the powers of 1/R: solutions at radii up to 700, fitted with integer powers
and with the power 3/2 added. limit_check.py compute -> data/closure/limit_check.json; limit_check.py: report."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
OUT = ROOT / "data/closure/limit_check.json"
CASES, RS = (("G-5.5", 0.25), ("G-5.5", 0.125), ("G-5.0", 0.25), ("G-5.8", 1 / 6)), (60.0, 90.0, 140.0, 220.0, 340.0, 500.0, 700.0)


def one(a):
    from round_drop import drop

    o = drop(*a, tries=1 if a[2] > 200 else 3)
    print(a, o["a4"], o["err"], flush=True)
    return dict(model=a[0], Lambda=a[1], R=o["R"], a4=o["a4"], err=o["err"])


if __name__ == "__main__":
    if sys.argv[1:] == ["compute"]:
        with ProcessPoolExecutor(2) as ex:
            json.dump(list(ex.map(one, [(*c, r) for c in CASES for r in RS])), open(OUT, "w"), indent=1)
    V, ref = json.load(open(OUT)), json.load(open(ROOT / "data/closure/round_drop.json"))
    for m, lam in CASES:
        v = [o for o in V if o["model"] == m and abs(o["Lambda"] - lam) < 1e-6]
        lim = [q["limit"]["a4"][0] for q in ref if q["kind"] == "large" and q["model"] == m and abs(q["Lambda"] - lam) < 1e-3][0]
        R, y = np.array([o["R"] for o in v]), np.array([o["a4"] for o in v]) * 1e4
        text = f"{m} Lambda {lam:.4f}: limit used {lim * 1e4:.3f}"
        for lo, p in ((130, (0, 1, 2)), (130, (0, 1, 2, 3)), (130, (0, 1, 1.5, 2)), (80, (0, 1, 1.5, 2, 3))):
            w = R > lo
            c = np.linalg.lstsq(np.stack([(100 / R[w]) ** k for k in p], 1), y[w], rcond=None)[0]
            text += f" | R > {lo} powers {p}: {c[0]:.3f}"
        print(text)
