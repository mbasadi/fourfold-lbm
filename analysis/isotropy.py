"""Shape-anisotropy diagnostics pre-registered on 2026-11-10 (MODEL_PLAN).

Descriptive only; nothing here passes or fails a solver.

Cylinders: the field is averaged along the axis; the centre is the periodic
centroid of the minority excess density; the level is found along 720 rays on a
cubic-spline interpolant (``map_coordinates``, order 3, periodic); the relative
radius deviation delta(theta) = r(theta)/mean(r) - 1 is Fourier-analysed.
a_n is the cos(n theta) coefficient relative to the lattice axes and b_n the
sin(n theta) one.

Balls: about 2000 Fibonacci directions. delta(n) is fitted with a constant, the
three translation terms n_x, n_y, n_z and the cubic harmonic
K4(n) = n_x^4 + n_y^4 + n_z^4 - 3/5, normalised to unit mean square on the
sphere. c4 is the K4 amplitude and the residual rms is what remains.

Level: the run's volume-matched level when it is stored; otherwise the level
whose enclosed volume equals the equimolar volume on the raw field (factor 1).

Subcommands: ``list`` (window runs), ``runs`` (measure the listed runs, cached),
``floor`` (synthetic tanh shapes at the production width), ``summary`` (tables for the
paper: amplitudes, floors, volume-matched area excess and spurious speeds).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "paper" / "scripts"))

GENERATED = ROOT / "paper" / "generated"
OUT = ROOT / "results" / "queue" / "isotropy"
N_THETA = 720
N_SPHERE = 2000
W0 = 2.853086805802012
RHO_L = 2.2469301651685667
RHO_V = 0.055759661281720184


# ------------------------------------------------------------------ geometry


def fibonacci_sphere(count: int = N_SPHERE) -> np.ndarray:
    index = np.arange(count, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * index / count
    radius = np.sqrt(1.0 - z * z)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    phi = golden * index
    return np.stack((radius * np.cos(phi), radius * np.sin(phi), z), axis=1)


def k4(directions: np.ndarray) -> np.ndarray:
    raw = np.sum(directions**4, axis=1) - 0.6
    return raw / math.sqrt(float(np.mean(raw**2)))


def periodic_centroid(weight: np.ndarray) -> np.ndarray:
    """Circular mean of each axis, in lattice coordinates."""
    centre = []
    for axis in range(weight.ndim):
        length = weight.shape[axis]
        others = tuple(item for item in range(weight.ndim) if item != axis)
        profile = weight.sum(axis=others)
        angle = 2.0 * math.pi * np.arange(length) / length
        mean = math.atan2(
            float(np.sum(profile * np.sin(angle))),
            float(np.sum(profile * np.cos(angle))),
        )
        centre.append((mean % (2.0 * math.pi)) * length / (2.0 * math.pi))
    return np.array(centre)


def ray_radii(
    coefficients: np.ndarray,
    centre: np.ndarray,
    directions: np.ndarray,
    level: float,
    guess: float,
    inside_high: bool,
) -> np.ndarray:
    """Distance from ``centre`` to ``level`` along each direction (cubic spline, periodic).

    A coarse scan over [0.4, 1.6] x guess brackets the outermost crossing; bisection
    on the spline then refines it to 1e-10 lattice units.
    """
    samples = np.linspace(0.4 * guess, 1.6 * guess, 241)
    dims = directions.shape[1]
    points = centre[None, None, :] + samples[None, :, None] * directions[:, None, :]
    values = map_coordinates(
        coefficients,
        points.reshape(-1, dims).T,
        order=3,
        mode="grid-wrap",
        prefilter=False,
    ).reshape(points.shape[:2])
    sign = values - level if inside_high else level - values
    inside = sign > 0.0
    # last inside sample followed by an outside sample
    change = inside[:, :-1] & ~inside[:, 1:]
    if not np.all(np.any(change, axis=1)):
        raise ValueError("a ray has no crossing in the scan window")
    last = change.shape[1] - 1 - np.argmax(change[:, ::-1], axis=1)
    low = samples[last].copy()
    high = samples[last + 1].copy()
    for _ in range(40):
        mid = 0.5 * (low + high)
        coords = centre[None, :] + mid[:, None] * directions
        value = map_coordinates(
            coefficients, coords.T, order=3, mode="grid-wrap", prefilter=False
        )
        go_out = (value - level > 0.0) if inside_high else (level - value > 0.0)
        low = np.where(go_out, mid, low)
        high = np.where(go_out, high, mid)
    return 0.5 * (low + high)


def cylinder_modes(
    section: np.ndarray, level: float, inside_high: bool, guess: float
) -> dict[str, Any]:
    coefficients = spline_filter(section, order=3, mode="grid-wrap")
    excess = (
        np.clip(section - level, 0.0, None)
        if inside_high
        else np.clip(level - section, 0.0, None)
    )
    centre = periodic_centroid(excess)
    theta = 2.0 * math.pi * np.arange(N_THETA) / N_THETA
    # array axes are (row, column); direction (cos, sin) is along (axis 0, axis 1)
    directions = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    radius = ray_radii(coefficients, centre, directions, level, guess, inside_high)
    mean = float(np.mean(radius))
    delta = radius / mean - 1.0
    modes = {}
    for order in range(1, 13):
        modes[f"a{order}"] = float(2.0 * np.mean(delta * np.cos(order * theta)))
        modes[f"b{order}"] = float(2.0 * np.mean(delta * np.sin(order * theta)))
    kept = delta.copy()
    for order in (1, 4, 8):
        kept -= modes[f"a{order}"] * np.cos(order * theta) + modes[
            f"b{order}"
        ] * np.sin(order * theta)
    eta_pred = sum(
        (order**2 - 1) * (modes[f"a{order}"] ** 2 + modes[f"b{order}"] ** 2) / 4.0
        for order in range(2, 13)
    )
    return {
        "centre": centre.tolist(),
        "mean_radius": mean,
        "a4": modes["a4"],
        "b4": modes["b4"],
        "a8": modes["a8"],
        "b8": modes["b8"],
        "a1": modes["a1"],
        "b1": modes["b1"],
        "rms_remainder": float(np.sqrt(np.mean(kept**2))),
        "rms_total": float(np.sqrt(np.mean(delta**2))),
        "eta_predicted": float(eta_pred),
        "modes": modes,
    }


def ball_modes(
    field: np.ndarray, level: float, inside_high: bool, guess: float
) -> dict[str, Any]:
    coefficients = spline_filter(field, order=3, mode="grid-wrap")
    excess = (
        np.clip(field - level, 0.0, None)
        if inside_high
        else np.clip(level - field, 0.0, None)
    )
    centre = periodic_centroid(excess)
    directions = fibonacci_sphere()
    radius = ray_radii(coefficients, centre, directions, level, guess, inside_high)
    mean = float(np.mean(radius))
    delta = radius / mean - 1.0
    harmonic = k4(directions)
    design = np.column_stack((np.ones(len(delta)), directions, harmonic))
    solution, *_ = np.linalg.lstsq(design, delta, rcond=None)
    residual = delta - design @ solution
    c4 = float(solution[4])
    return {
        "centre": centre.tolist(),
        "mean_radius": mean,
        "c4": c4,
        "translation": [float(item) for item in solution[1:4]],
        "rms_residual": float(np.sqrt(np.mean(residual**2))),
        "rms_total": float(np.sqrt(np.mean((delta - np.mean(delta)) ** 2))),
        "eta_predicted_k4": 9.0 * c4**2,
    }


# ------------------------------------------------------------------ levels


def raw_level(field: np.ndarray, phi: float) -> float:
    from finite_size import match_level

    matched = match_level(np.asarray(field, dtype=np.float64), phi * float(field.size))
    if matched is None:
        raise ValueError("no level encloses the equimolar volume")
    return float(matched[0])


def measure_run(
    path: Path,
    kind: str,
    phi: float,
    radius: float,
    level: float | None,
    axis: str | None,
) -> dict[str, Any]:
    from torusbench.io import load_density

    field = np.asarray(load_density(path), dtype=np.float64)
    source = "stored volume-matched"
    if level is None:
        level = raw_level(field, phi)
        source = "factor-1 volume-matched"
    inside_high = True  # the minority phase is the liquid in every run used here
    started = time.monotonic()
    if kind == "cylinder":
        axis_index = {"x": 2, "y": 1, "z": 0}.get(axis or "z", 0)
        section = field.mean(axis=axis_index)
        out = cylinder_modes(section, level, inside_high, radius)
        out["axis_index_averaged"] = axis_index
    else:
        out = ball_modes(field, level, inside_high, radius)
    out["level"] = level
    out["level_source"] = source
    out["seconds"] = time.monotonic() - started
    return out


# ------------------------------------------------------------------ synthetic floor


def synthetic(length: int, kind: str, radius: float, offset: float) -> np.ndarray:
    grid = np.arange(length, dtype=np.float64)
    centre = length / 2.0 + offset
    d = (grid - centre + length / 2.0) % length - length / 2.0
    if kind == "ball":
        r = np.sqrt(
            d[:, None, None] ** 2 + d[None, :, None] ** 2 + d[None, None, :] ** 2
        )
    else:
        r2d = np.sqrt(d[None, :, None] ** 2 + d[None, None, :] ** 2)
        r = np.broadcast_to(r2d, (length, length, length))
    return 0.5 * (RHO_L + RHO_V) - 0.5 * (RHO_L - RHO_V) * np.tanh(
        2.0 * (r - radius) / W0
    )


def cmd_floor(args: argparse.Namespace) -> int:
    cases = [
        (64, "ball", 21.0),
        (64, "cylinder", 14.2),
        (64, "cylinder", 20.4),
        (96, "ball", 31.6),
        (96, "cylinder", 21.3),
        (96, "cylinder", 30.5),
        (128, "ball", 42.2),
        (128, "cylinder", 28.4),
        (128, "cylinder", 40.7),
        (192, "ball", 63.0),
        (192, "cylinder", 42.6),
        (192, "cylinder", 61.0),
        (256, "ball", 84.0),
        (256, "cylinder", 56.8),
        (256, "cylinder", 81.4),
    ]
    rows = []
    for length, kind, radius in cases:
        if length > int(args.max_length):
            continue
        for label, offset in (("site", 0.0), ("cell", 0.5), ("quarter", 0.25)):
            field = synthetic(length, kind, radius, offset)
            level = 0.5 * (RHO_L + RHO_V)
            if kind == "cylinder":
                out = cylinder_modes(field.mean(axis=0), level, True, radius)
                value = math.hypot(out["a4"], out["b4"])
            else:
                out = ball_modes(field, level, True, radius)
                value = abs(out["c4"])
            rows.append(
                {
                    "L": length,
                    "kind": kind,
                    "R": radius,
                    "offset": label,
                    "amplitude": value,
                    "rms_total": out["rms_total"],
                    "mean_radius": out["mean_radius"],
                }
            )
            print(length, kind, radius, label, f"{value:.3e}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "floor.json").write_text(
        json.dumps({"w0": W0, "rows": rows}, indent=1) + "\n"
    )
    return 0


# ------------------------------------------------------------------ runs


def cmd_runs(args: argparse.Namespace) -> int:
    listing = json.loads(Path(args.listing).read_text())
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    budget = float(args.seconds)
    started = time.monotonic()
    done = 0
    for row in listing["runs"]:
        target = cache_dir / f"{row['run_id']}.json"
        if target.is_file():
            continue
        if time.monotonic() - started > budget:
            break
        path = ROOT / row["run_dir"] / "rho.npz"
        try:
            result = measure_run(
                path,
                row["kind"],
                float(row["phi_eq"]),
                float(row["R_eq"]),
                row.get("level"),
                row.get("axis"),
            )
        except (ValueError, OSError) as exc:
            result = {"missing": f"{type(exc).__name__}: {exc}"}
        target.write_text(json.dumps({**row, **result}, indent=1) + "\n")
        done += 1
    remaining = sum(
        1
        for row in listing["runs"]
        if not (cache_dir / f"{row['run_id']}.json").is_file()
    )
    print(json.dumps({"measured": done, "remaining": remaining}))
    return 0


def _axis_of(run_dir: Path) -> str | None:
    """Stored cylinder axis; replicate and sc6 folders have no analysis, so read run.yaml."""
    path = run_dir / "analysis.json"
    if path.is_file():
        value = json.loads(path.read_text()).get("axis")
        if isinstance(value, list) and len(value) == 3:
            # analysis.json stores the axis as an (x, y, z) unit vector
            return "xyz"[max(range(3), key=lambda item: abs(float(value[item])))]
        if value:
            return str(value)
    spec = run_dir / "run.yaml"
    if spec.is_file():
        for line in spec.read_text().splitlines():
            if line.strip().startswith("axis:"):
                return line.split(":", 1)[1].strip().strip("'\"") or None
    return None


def _radius_of(run_dir: Path, kind: str, phi: float, length: int) -> float | None:
    """Stored equimolar radius, or the Section 2 radius at the run's equimolar fraction."""
    if not (run_dir / "rho.npz").is_file():
        return None
    path = run_dir / "analysis.json"
    if path.is_file():
        value = json.loads(path.read_text()).get("R_eq")
        if value is not None:
            return float(value)
    if kind == "ball":
        return length * (3.0 * phi / (4.0 * math.pi)) ** (1.0 / 3.0)
    return length * math.sqrt(phi / math.pi)


def cmd_list(args: argparse.Namespace) -> int:
    """Production windows, seed-shift replicates and sc6 window cylinders."""
    rows: list[dict[str, Any]] = []
    stored = json.loads((GENERATED / "volume_matched_crossings.json").read_text())
    queue = ROOT / "results" / "queue"
    for row in stored["runs"]:
        run_dir = queue / "e3" / str(row["run_id"])
        rows.append(
            {
                "group": "production",
                "run_id": str(row["run_id"]),
                "run_dir": run_dir.relative_to(ROOT).as_posix(),
                "kind": str(row["kind"]),
                "L": int(row["L"]),
                "phi_eq": float(row["phi_eq"]),
                "R_eq": float(row["R_eq"]),
                "level": row.get("level"),
                "axis": _axis_of(run_dir),
                "series": list(row.get("series", [])),
            }
        )
    replicates = json.loads((GENERATED / "replicates.json").read_text())
    for row in replicates["runs"]:
        run_dir = queue / "revision-replicates" / str(row["run_id"])
        radius = _radius_of(
            run_dir, str(row["kind"]), float(row["phi_eq"]), int(row["L"])
        )
        if radius is None:
            continue
        rows.append(
            {
                "group": "replicate",
                "run_id": str(row["run_id"]),
                "run_dir": run_dir.relative_to(ROOT).as_posix(),
                "kind": str(row["kind"]),
                "L": int(row["L"]),
                "phi_eq": float(row["phi_eq"]),
                "R_eq": radius,
                "level": None,
                "axis": _axis_of(run_dir),
                "delta": row.get("delta"),
            }
        )
    control = json.loads((GENERATED / "control_sc6.json").read_text())
    for row in control["window_excess"]:
        if str(row["kind"]) != "cylinder":
            continue
        run_dir = queue / "revision-sc6" / str(row["run_id"])
        radius = _radius_of(run_dir, "cylinder", float(row["phi_eq"]), int(row["L"]))
        if radius is None:
            continue
        rows.append(
            {
                "group": "sc6",
                "run_id": str(row["run_id"]),
                "run_dir": run_dir.relative_to(ROOT).as_posix(),
                "kind": "cylinder",
                "L": int(row["L"]),
                "phi_eq": float(row["phi_eq"]),
                "R_eq": radius,
                "level": None,
                "axis": _axis_of(run_dir),
                "relative_excess": row.get("relative_excess"),
            }
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "listing.json").write_text(json.dumps({"runs": rows}, indent=1) + "\n")
    dirs = sorted({row["run_dir"] for row in rows})
    (OUT / "dirs.txt").write_text("\n".join(dirs) + "\n")
    print(len(rows), "runs", len(dirs), "dirs")
    return 0


# ------------------------------------------------------------------ summary


def _exact_area(kind: str, phi: float) -> float:
    if kind == "ball":
        return (36.0 * math.pi) ** (1.0 / 3.0) * phi ** (2.0 / 3.0)
    return 2.0 * math.sqrt(math.pi * phi)


def _power_law(points: list[tuple[float, float]]) -> dict[str, float] | None:
    """Least-squares fit of log|y| = log A + p log x."""
    usable = [(x, abs(y)) for x, y in points if x > 0 and y != 0]
    if len(usable) < 3:
        return None
    lx = np.log([x for x, _ in usable])
    ly = np.log([y for _, y in usable])
    design = np.vstack([np.ones_like(lx), lx]).T
    coef, *_ = np.linalg.lstsq(design, ly, rcond=None)
    residual = ly - design @ coef
    dof = max(1, len(usable) - 2)
    cov = np.linalg.inv(design.T @ design) * float(residual @ residual) / dof
    return {
        "prefactor": float(math.exp(coef[0])),
        "power": float(coef[1]),
        "power_stderr": float(math.sqrt(cov[1, 1])),
        "n": len(usable),
    }


def _speed(run_dir: Path) -> float | None:
    path = run_dir / "summary.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text()).get("max_speed")
    return None if value is None else float(value)


def cmd_summary(args: argparse.Namespace) -> int:
    cache = [
        json.loads(path.read_text()) for path in sorted((OUT / "cache").glob("*.json"))
    ]
    cache = [row for row in cache if "missing" not in row]
    width = (
        float(
            json.loads((GENERATED / "volume_matched_crossings.json").read_text()).get(
                "interface_width", 0.0
            )
            or 0.0
        )
        or 3.1344362254909353
    )
    groups: dict[str, dict[str, Any]] = {}
    for row in cache:
        key = f"{row['group']}:{row['kind']}:{row['L']}"
        block = groups.setdefault(
            key,
            {"group": row["group"], "kind": row["kind"], "L": row["L"], "rows": []},
        )
        block["rows"].append(row)
    out_groups = []
    for key in sorted(
        groups, key=lambda k: (groups[k]["group"], groups[k]["kind"], groups[k]["L"])
    ):
        block = groups[key]
        rows = block["rows"]
        radii = [float(r["R_eq"]) for r in rows]
        item: dict[str, Any] = {
            "group": block["group"],
            "kind": block["kind"],
            "L": block["L"],
            "n": len(rows),
            "R_min": min(radii),
            "R_max": max(radii),
        }
        if block["kind"] == "cylinder":
            a4 = [float(r["a4"]) for r in rows]
            item.update(
                {
                    "a4_min": min(a4),
                    "a4_max": max(a4),
                    "a4_abs_max": max(abs(v) for v in a4),
                    "a4_abs_min": min(abs(v) for v in a4),
                    "a4_negative": sum(1 for v in a4 if v < 0),
                    "eta_predicted_max": max(float(r["eta_predicted"]) for r in rows),
                    "eta_predicted_min": min(float(r["eta_predicted"]) for r in rows),
                    "rms_remainder_max": max(float(r["rms_remainder"]) for r in rows),
                }
            )
        else:
            c4 = [float(r["c4"]) for r in rows]
            item.update(
                {
                    "c4_min": min(c4),
                    "c4_max": max(c4),
                    "rms_residual_max": max(float(r["rms_residual"]) for r in rows),
                    "eta_k4_max": max(float(r["eta_predicted_k4"]) for r in rows),
                }
            )
        out_groups.append(item)
    floor = json.loads((OUT / "floor.json").read_text())
    floors: dict[str, float] = {}
    for row in floor["rows"]:
        key = f"{row['kind']}:{row['L']}"
        floors[key] = max(floors.get(key, 0.0), float(row["amplitude"]))
    fits = {}
    for kind, name in (("cylinder", "a4"), ("ball", "c4")):
        points = [
            (float(r["R_eq"]) / width, float(r[name]))
            for r in cache
            if r["group"] == "production" and r["kind"] == kind
        ]
        fits[f"production_{kind}_{name}_vs_R_over_w"] = _power_law(points)
    # The two cylinder windows separately: within a box the amplitude varies by up to a
    # factor of three between runs of nearly equal radius, so one law over both windows hides
    # a dependence on the window (volume fraction) as well as on R/w.
    for window, inside in (
        ("m1", lambda phi: phi < 0.25),
        ("m2", lambda phi: phi >= 0.25),
    ):
        points = [
            (float(r["R_eq"]) / width, float(r["a4"]))
            for r in cache
            if r["group"] == "production"
            and r["kind"] == "cylinder"
            and inside(float(r["phi_eq"]))
        ]
        fits[f"production_cylinder_a4_{window}_window"] = _power_law(points)
        scaled = [a4 * radius for radius, a4 in points]
        fits[f"production_cylinder_a4_{window}_window"]["A_min"] = min(scaled)
        fits[f"production_cylinder_a4_{window}_window"]["A_max"] = max(scaled)
        by_length: dict[str, float] = {}
        for r in cache:
            if (
                r["group"] == "production"
                and r["kind"] == "cylinder"
                and inside(float(r["phi_eq"]))
            ):
                key = str(int(r["L"]))
                by_length[key] = max(by_length.get(key, 0.0), abs(float(r["a4"])))
        fits[f"production_cylinder_a4_{window}_window"]["a4_abs_max_by_L"] = by_length
    # volume-matched area excess of the production window runs at f = 4
    stored = json.loads((GENERATED / "volume_matched_crossings.json").read_text())
    measured = {row["run_id"]: row for row in cache if row["group"] == "production"}
    excess_rows = []
    areas_path = ROOT / "results" / "queue" / "vm-revision3" / "areas.json"
    uniform = (
        json.loads(areas_path.read_text())["entries"] if areas_path.is_file() else {}
    )
    for run in stored["runs"]:
        area = run.get("area_over_L2") if int(run["factor"]) == 4 else None
        if area is None:
            entry = uniform.get(f"results/queue/e3/{run['run_id']}|final|4|light")
            area = None if entry is None else entry.get("area_over_L2")
        if area is None:
            continue
        eta = float(area) / _exact_area(run["kind"], float(run["phi_eq"])) - 1.0
        shape = measured.get(run["run_id"])
        predicted = None
        if shape is not None:
            predicted = float(
                shape["eta_predicted"]
                if run["kind"] == "cylinder"
                else shape["eta_predicted_k4"]
            )
        excess_rows.append(
            {
                "run_id": run["run_id"],
                "kind": run["kind"],
                "L": int(run["L"]),
                "R_eq": float(run["R_eq"]),
                "eta_vm": eta,
                "eta_shape": predicted,
                "speed": _speed(ROOT / "results" / "queue" / "e3" / run["run_id"]),
            }
        )
    excess: dict[str, dict[str, float]] = {}
    for row in excess_rows:
        key = f"{row['kind']}:{row['L']}"
        block = excess.setdefault(
            key, {"eta_min": 1.0, "eta_max": -1.0, "speed_min": 1.0, "speed_max": 0.0}
        )
        block["eta_min"] = min(block["eta_min"], row["eta_vm"])
        block["eta_max"] = max(block["eta_max"], row["eta_vm"])
        if row["speed"] is not None:
            block["speed_min"] = min(block["speed_min"], row["speed"])
            block["speed_max"] = max(block["speed_max"], row["speed"])
    control = json.loads((GENERATED / "control_sc6.json").read_text())
    sc6: dict[str, dict[str, float]] = {}
    for row in control["window_excess"]:
        if row["kind"] != "cylinder" or row.get("relative_excess") is None:
            continue
        key = f"cylinder:{row['L']}"
        block = sc6.setdefault(key, {"eta_min": 1.0, "eta_max": -1.0, "speed_max": 0.0})
        block["eta_min"] = min(block["eta_min"], float(row["relative_excess"]))
        block["eta_max"] = max(block["eta_max"], float(row["relative_excess"]))
        speed = _speed(ROOT / "results" / "queue" / "revision-sc6" / row["run_id"])
        if speed is not None:
            block["speed_max"] = max(block["speed_max"], speed)
            block["speed_min"] = min(block.get("speed_min", 1.0), speed)
    payload = {
        "interface_width": width,
        "groups": out_groups,
        "floor_max": floors,
        "fits": fits,
        "production_excess": excess,
        "production_excess_rows": excess_rows,
        "sc6_excess": sc6,
        "speed_definition": "summary max_speed: max |u| over the box at the stop step, "
        "u = (sum_i f_i e_i + F/2) / rho (Guo velocity)",
    }
    (GENERATED / "isotropy.json").write_text(json.dumps(payload, indent=1) + "\n")
    print("wrote", GENERATED / "isotropy.json")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    runs = sub.add_parser("runs")
    runs.add_argument("listing")
    runs.add_argument("--seconds", type=float, default=1.0e9)
    floor = sub.add_parser("floor")
    floor.add_argument("--max-length", type=int, default=256)
    sub.add_parser("summary")
    args = parser.parse_args()
    handlers = {
        "list": cmd_list,
        "runs": cmd_runs,
        "floor": cmd_floor,
        "summary": cmd_summary,
    }
    raise SystemExit(handlers[args.command](args))


if __name__ == "__main__":
    main()
