"""(Lambda, R) map of the mean fourfold amplitude (step 3).

Each job is one TRT drop: Lambda via TRT_LAMBDA, tau+ fixed, one initial radius. Four initial
radii a quarter lattice unit apart per (Lambda, R target) sample one registration period.
A snapshot at 3/4 of the run checks convergence. Results are appended to a JSONL file.

Usage: map_runs.py OUT.jsonl [--quick] [--procs N]
"""

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import an
import numpy as np

LAMBDAS = [
    0.02,
    0.04,
    0.0625,
    1 / 12,
    0.1,
    0.125,
    1 / 6,
    0.2,
    0.25,
    0.35,
    0.5625,
    1.0,
    2.25,
]
SIZES = {
    13: (64, 40000),
    20: (96, 80000),
    26: (128, 120000),
    40: (192, 200000),
}  # R target: (box, steps)
CHECKS = [
    (0.1, 2.0, 26),
    (2.25, 2.0, 26),
]  # (Lambda, tau+, R): Lambda-only check at another viscosity


def jobs(quick=False):
    out = []
    sizes = {13: (64, 4000)} if quick else SIZES
    lams = [0.1, 0.25] if quick else LAMBDAS
    for lam in lams:
        for rt, (box, steps) in sizes.items():
            for k in range(4):
                out.append(
                    {
                        "lam": lam,
                        "taup": 1.0,
                        "rt": rt,
                        "r0": rt + 0.3 + 0.25 * k,
                        "box": box,
                        "steps": steps,
                    }
                )
    if not quick:
        for lam, tp, rt in CHECKS:
            box, steps = SIZES[rt]
            for k in range(4):
                out.append(
                    {
                        "lam": lam,
                        "taup": tp,
                        "rt": rt,
                        "r0": rt + 0.3 + 0.25 * k,
                        "box": box,
                        "steps": steps,
                    }
                )
    out.sort(key=lambda j: -(j["box"] ** 2) * j["steps"])  # longest first
    return out


def measure(path, box):
    a = an.load(path, box)
    o = an.measure(a[0])
    return {
        "Req": o["Req"],
        "a4R": o["a4"] * o["Req"],
        "umax": float(np.hypot(a[1], a[2]).max()),
        "rho_v": o["rout"],
        "rho_l": o["rin"],
    }


def run(job):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "f.bin"
        snap = job["steps"] * 3 // 4
        box = job["box"]
        args = [
            str(ROOT / "solver" / "sc2d"),
            str(box),
            str(job["r0"]),
            str(box / 2),
            str(box / 2),
            str(job["steps"]),
            str(out),
            str(job["taup"]),
            "-5.5",
            "2.853086805802012",
            "2.2469301651685667",
            "0.055759661281720184",
            str(snap),
        ]
        env = {**os.environ, "OMP_NUM_THREADS": "1", "TRT_LAMBDA": repr(job["lam"])}
        try:
            subprocess.run(args, check=True, env=env, capture_output=True)
            res = dict(job, **measure(out, box))
            res["a4R_snap"] = measure(Path(f"{out}.{snap}"), box)["a4R"]
        except Exception as e:  # noqa: BLE001  (keep going; record the failure)
            res = dict(job, error=str(e)[:300])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    js = jobs(a.quick)
    done = set()
    if Path(a.out).exists():
        with open(a.out) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["lam"], r["taup"], r["r0"]))
    js = [j for j in js if (j["lam"], j["taup"], j["r0"]) not in done]
    print(f"{len(js)} jobs on {a.procs} processes", flush=True)
    with mp.Pool(a.procs) as pool, open(a.out, "a") as f:
        for r in pool.imap_unordered(run, js):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(
                r.get("lam"),
                r.get("rt"),
                r.get("r0"),
                r.get("a4R", r.get("error")),
                flush=True,
            )
