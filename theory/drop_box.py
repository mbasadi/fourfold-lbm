"""Test of the box estimate of theory/sphere_box.py in two dimensions, where drops in boxes of two sizes exist.

The vapor carries the mode-4 Stokes flow of the theory (round_drop.py). The images change its stresses: no normal velocity and no shear on the faces of the
square cell. The flux through the interface is kept, a common tangential velocity restores the shear balance, and 15 sigma da4 = R d[Sigma_rr].
Measured: node-held drops at tau+ = 1 in boxes of about 5R (symmetric_map.json) and 8R (symmetric_drops.json), corrected for their slightly different radii
with the theory. m_v and t_v of round_drop.py are mass fluxes. -> data/closure/drop_box.json"""
import json
from pathlib import Path

import numpy as np

import round_drop as rd

ROOT = Path(__file__).resolve().parents[1]
BOX = {13: 64, 20: 96, 26: 128, 40: 192}
NU = 1 / 6


# psi = r^p sin(n theta): u_r = n r^(p-1) cos, u_t = -p r^(p-1) sin, viscosity 1, r = 1
def srr(p, n):
    return -(0.0 if abs(p) == n else n * (p * p - n * n) / (p - 2)) + 2 * n * (p - 1)


def srt(p, n):
    return -p * (p - 2) - n * n


def two(ps):
    return np.array([[srr(p, 4) for p in ps], [srt(p, 4) for p in ps]]) @ np.linalg.inv(np.array([[4, 4], [-ps[0], -ps[1]]], float))


INNER, OUTER = two((4, 6)), two((-4, -2))


def cell(h, kmax=14):
    """(u_r, u_t) at r = 1 -> (Sigma_rr, Sigma_rt) of mode 4 for the fluid between the circle and the square of half side h"""
    ns = [4 * k for k in range(1, kmax + 1)]
    cols = [(p, n, h**-p if p > 0 else 1.0) for n in ns for p in (n, n + 2, -n, -n + 2)]
    y = np.tan((np.arange(80) + 0.5) / 80 * np.pi / 4) * h
    r, th = np.hypot(h, y), np.arctan2(y, h)
    a = np.concatenate([np.array([s * r**p * np.sin(n * th) for p, n, s in cols]).T, np.array([s * (p * p - n * n) * r ** (p - 2) * np.sin(n * th) * h * h for p, n, s in cols]).T])
    c = np.array([row for m in ns for row in ([s * n * (n == m) for p, n, s in cols], [-s * p * (n == m) for p, n, s in cols])])
    null = np.linalg.svd(c)[2][len(c) :].T
    out = np.zeros((2, 2))
    for j in (0, 1):
        x0 = np.linalg.lstsq(c, np.eye(len(c))[j], rcond=None)[0]
        x = x0 + null @ np.linalg.lstsq(a @ null, -a @ x0, rcond=1e-14)[0]
        out[:, j] = [sum(v * s * f(p, n) for v, (p, n, s) in zip(x, cols) if n == 4) for f in (srr, srt)]
    return out


def shift(o, h):
    m = cell(h)
    d = (m - OUTER) @ [o["m_v"], o["t_v"]]
    du = -d[1] / (m[1, 1] * o["rho_out"] - INNER[1, 1] * o["rho_in"])
    return NU * (d[0] + (m[0, 1] * o["rho_out"] - INNER[0, 1] * o["rho_in"]) * du) / (15 * o["sigma"])


def main():
    D = ROOT / "data/closure"
    small, large = (json.load(open(D / f))["runs"] for f in ("symmetric_map.json", "symmetric_drops.json"))
    out = []
    for G in (-5.5, -5.0):
        for lam in (0.125, 1 / 6, 0.25, 0.35):
            for Rt in (20, 40):
                a = [r for r in small if r["G"] == G and abs(r["Lambda"] - lam) < 1e-3 and r["Rt"] == Rt]
                b = [r for r in large if r["G"] == G and abs(r["Lambda"] - lam) < 1e-3 and r["Rt"] == Rt and r["taup"] == 1]
                if len(a) < 4 or len(b) < 4:
                    continue
                Ra, Rb = (float(np.mean([r["R"] for r in q])) for q in (a, b))
                oa, ob = rd.drop(f"G{G}", lam, Ra), rd.drop(f"G{G}", lam, Rb)
                measured = np.mean([r["a4R"] for r in a]) / Ra - np.mean([r["a4"] for r in b]) - oa["contour"] + ob["contour"]
                estimate = shift(oa, BOX[Rt] / 2 / Ra) - shift(ob, 4 * Rt / Rb)
                out.append(dict(G=G, Lambda=lam, R=Ra, box=BOX[Rt], measured=float(measured), estimate=float(estimate)))
                print(f"G {G} Lambda {lam:.3f} R {Ra:.1f}: a4(box {BOX[Rt]}) - a4(box {8 * Rt}) measured {measured * 1e4:+.2f}, estimate {estimate * 1e4:+.2f} (1e-4)")
    json.dump(out, open(D / "drop_box.json", "w"), indent=1)


if __name__ == "__main__":
    main()
