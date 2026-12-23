"""Shape of two- and three-dimensional drops: amplitudes of the lattice harmonics.

Cylinders: the center is the periodic centroid of the minority excess density; the level is found along 720 rays on a
cubic-spline interpolant (``map_coordinates``, order 3, periodic); the relative
radius deviation delta(theta) = r(theta)/mean(r) - 1 is Fourier-analysed.
a_n is the cos(n theta) coefficient relative to the lattice axes and b_n the
sin(n theta) one.

Balls: about 2000 Fibonacci directions. delta(n) is fitted with a constant, the
three translation terms n_x, n_y, n_z and the cubic harmonic
K4(n) = n_x^4 + n_y^4 + n_z^4 - 3/5, normalised to unit mean square on the
sphere. c4 is the K4 amplitude and the residual rms is what remains.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

N_THETA = 720
N_SPHERE = 2000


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
