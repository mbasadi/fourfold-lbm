"""(Lambda, R) map of the mean fourfold amplitude (step 3).

Each job is one TRT drop: Lambda via TRT_LAMBDA, tau+ fixed, one initial radius. Four initial
radii a quarter lattice unit apart per (Lambda, R target) sample one registration period.
A snapshot at 3/4 of the run checks convergence. Results are appended to a JSONL file.

Usage: map_runs.py OUT.jsonl [--quick] [--procs N]
"""

import argparse
import functools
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
import an3d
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

# map2: robustness of A and B. Variants of the interface width (G) and of the force stencil.
DEFAULT = {
    "G": -5.5,
    "rhol": 2.2469301651685667,
    "rhov": 0.055759661281720184,
    "stencil": "0",
}
VARIANTS = {
    "G-5.0": {"G": -5.0, "rhol": 1.888335, "rhov": 0.119346, "stencil": "0"},
    "G-5.8": {"G": -5.8, "rhol": 2.449582, "rhov": 0.031463, "stencil": "0"},
    "stencil6": {**DEFAULT, "stencil": "6"},
    "stencil8": {**DEFAULT, "stencil": "8"},
    # (1 - a) D2Q9 + a stencil6 force weights (solver env FORCE_MIX): sixth-moment anisotropy x (1 - a)
    "mix0.5": {**DEFAULT, "mix": 0.5},
    "mix-0.5": {**DEFAULT, "mix": -0.5},
}
LAMBDAS2 = [0.0625, 0.1, 1 / 6, 0.25, 0.35, 1.0]
SIZES2 = {13: (64, 50000), 20: (96, 100000), 26: (128, 160000)}


def jobs2(variants=None, lams=None):
    out = []
    for name, v in VARIANTS.items():
        if variants and name not in variants:
            continue
        for lam in lams or LAMBDAS2:
            for rt, (box, steps) in SIZES2.items():
                for k in range(4):
                    out.append(
                        {
                            "variant": name,
                            **v,
                            "lam": lam,
                            "taup": 1.0,
                            "rt": rt,
                            "r0": rt + 0.3 + 0.25 * k,
                            "box": box,
                            "steps": steps,
                        }
                    )
    out.sort(key=lambda j: -(j["box"] ** 2) * j["steps"])
    return out


# map3d: D3Q19 spheres, TRT at tau+ = 1, D3Q19 force stencil.
LAMBDAS3 = [0.1, 0.2, 0.25, 0.3, 0.35, 0.5]
SIZES3 = {13: (64, 40000), 20: (96, 80000)}


def jobs3d(quick=False, sizes=None, lams=None):
    out = []
    sizes = {8: (32, 3000)} if quick else (sizes or SIZES3)
    for lam in [0.25] if quick else (lams or LAMBDAS3):
        for rt, (box, steps) in sizes.items():
            for k in range(4):
                out.append(
                    {
                        "dim": 3,
                        "lam": lam,
                        "taup": 1.0,
                        "rt": rt,
                        "r0": rt + 0.3 + 0.25 * k,
                        "box": box,
                        "steps": steps,
                    }
                )
    out.sort(key=lambda j: -(j["box"] ** 3) * j["steps"])
    return out


def run3d(job, threads):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "f.bin"
        snap = job["steps"] * 3 // 4
        box = job["box"]
        c = str(box / 2)
        args = [
            str(ROOT / "solver" / "sc3d"),
            str(box),
            str(box),
            str(job["r0"]),
            c,
            c,
            c,
            str(job["steps"]),
            str(out),
            str(job["taup"]),
            "-5.5",
            "2.853086805802012",
            "2.2469301651685667",
            "0.055759661281720184",
            str(snap),
        ]
        env = {
            **os.environ,
            "OMP_NUM_THREADS": str(threads),
            "TRT_LAMBDA": repr(job["lam"]),
        }
        try:
            subprocess.run(args, check=True, env=env, capture_output=True)
            res = dict(job)
            for name, path in (("", out), ("_snap", Path(f"{out}.{snap}"))):
                a = an3d.load(path, box)
                o = an3d.measure(a[0])
                res["c4R" + name] = o["c4"] * o["Req"]
                if not name:
                    res.update(
                        Req=o["Req"],
                        rho_v=o["rout"],
                        rho_l=o["rin"],
                        umax=float(np.sqrt((a[1:4] ** 2).sum(0)).max()),
                        rms_res=o["rms_residual"],
                    )
        except Exception as e:  # noqa: BLE001  (keep going; record the failure)
            res = dict(job, error=str(e)[:300])
    return res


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
            repr(job.get("G", -5.5)),
            "2.853086805802012",
            repr(job.get("rhol", 2.2469301651685667)),
            repr(job.get("rhov", 0.055759661281720184)),
            str(snap),
        ]
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "TRT_LAMBDA": repr(job["lam"]),
            "FORCE_STENCIL": job.get("stencil", "0"),
        }
        if "mix" in job:
            env["FORCE_MIX"] = repr(job["mix"])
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
    ap.add_argument(
        "--map2",
        action="store_true",
        help="robustness map (G and force-stencil variants)",
    )
    ap.add_argument("--variants", help="comma-separated map2 variants (default: all)")
    ap.add_argument(
        "--lams", help="comma-separated Lambda values for map2 (default: LAMBDAS2)"
    )
    ap.add_argument("--three-d", action="store_true", help="D3Q19 sphere map")
    ap.add_argument("--threads", type=int, default=1, help="OpenMP threads per 3D job")
    ap.add_argument(
        "--r26",
        action="store_true",
        help="3D spheres at R ~ 26 (128^3), Lambda 0.2-0.35",
    )
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.three_d:
        if a.r26:
            js = jobs3d(sizes={26: (128, 120000)}, lams=[0.2, 0.25, 0.3, 0.35])
        else:
            js = jobs3d(a.quick)
    elif a.map2:
        js = jobs2(
            a.variants.split(",") if a.variants else None,
            [float(x) for x in a.lams.split(",")] if a.lams else None,
        )
    else:
        js = jobs(a.quick)
    done = set()
    if Path(a.out).exists():
        with open(a.out) as f:
            for line in f:
                r = json.loads(line)
                done.add((r.get("variant", ""), r["lam"], r["taup"], r["r0"]))
    js = [
        j
        for j in js
        if (j.get("variant", ""), j["lam"], j["taup"], j["r0"]) not in done
    ]
    print(f"{len(js)} jobs on {a.procs} processes", flush=True)
    with mp.Pool(a.procs) as pool, open(a.out, "a") as f:
        worker = functools.partial(run3d, threads=a.threads) if a.three_d else run
        for r in pool.imap_unordered(worker, js):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(
                r.get("lam"),
                r.get("rt"),
                r.get("r0"),
                r.get("a4R", r.get("c4R", r.get("error"))),
                flush=True,
            )
