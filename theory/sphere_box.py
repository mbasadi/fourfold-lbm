"""Effect of the periodic images on the cubic deformation of a sphere.

The vapor carries the degree-4 Stokes flow of the theory (sphere_drop.py). In a periodic cubic box of side L the images change it: no normal velocity
and no shear stress on the faces of the cell. The flux through the interface is kept, a common tangential velocity restores the shear balance,
and the change of the normal stress gives 18 sigma dc = R d[Sigma_rr]. No input from drops.

Basis: Lamb's solution with solid harmonics of cubic symmetry, sums of P_n(n.a) over the axes and the body diagonals."""
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre as leg

ROOT = Path(__file__).resolve().parents[1]
AX = np.vstack([np.eye(3), -np.eye(3)])
DI = np.array([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)]) / np.sqrt(3)
RL, RV = 2.29, 0.0637


def solid(l, dirs, x, power):
    """h = r^power sum_a P_l(n.a) with power = l or -l-1 (harmonic), its gradient and Hessian"""
    f = lambda y: (lambda r, u: r**power * leg.legval((u[..., None, :] @ dirs.T)[..., 0, :], [0] * l + [1]).sum(-1))(np.linalg.norm(y, axis=-1), y / np.linalg.norm(y, axis=-1)[..., None])  # noqa: E731
    c, d = np.array([0] * l + [1.0]), dirs
    r = np.linalg.norm(x, axis=-1)[..., None]
    m = (x @ d.T) / r
    p, p1 = leg.legval(m, c), leg.legval(m, leg.legder(c))
    # grad (r^k P(m)) = r^(k-1) [(k P - m P') n + P' a]
    g = r ** (power - 1) * ((power * p - m * p1).sum(-1)[..., None] * x / r + p1 @ d)
    return f(x), g


def lamb(l, dirs, x, kind):
    """velocity of one Lamb solution: (inner or outer) x (pressure or potential part); viscosity 1"""
    n = l if kind[0] == "i" else -l - 1
    h, g = solid(l, dirs, x, n)
    if kind[1] == "f":
        return g
    r2 = (x**2).sum(-1)[..., None]
    return (n + 3) / (2 * (n + 1) * (2 * n + 3)) * r2 * g - n / ((n + 1) * (2 * n + 3)) * x * h[..., None]


SETS = [(4, AX), (6, AX), (8, AX), (10, AX), (12, AX), (12, DI), (14, AX), (16, AX), (16, DI)]


def degree4(kind):
    """radial and tangential amplitude (basis K n, grad K) and normal and shear stress of the degree-4 solutions at r = 1, K = sum_a P_4"""
    x0 = np.array([[0.48, 0.6, 0.64]])
    k, g = solid(4, AX, x0, 4)
    t = g - (g @ x0.T) * x0
    amp = lambda s: (lambda u: (float((u @ x0.T)[0, 0] / k[0]), float((u * t).sum() / (t * t).sum())))(lamb(4, AX, s * x0, kind))  # noqa: E731
    e = 1e-4
    (a, b), (ap, bp), (am, bm) = amp(1), amp(1 + e), amp(1 - e)
    p = 1.0 if kind[1] == "p" else 0.0
    return np.array([a, b]), np.array([-p + (ap - am) / e, (bp - bm) / (2 * e) - b + a])


def maps(kinds):
    v, s = zip(*(degree4(k) for k in kinds))
    return np.array(s).T @ np.linalg.inv(np.array(v).T)


def cell(h, nset=len(SETS), ng=14):
    """(m, t) -> (Sigma_rr, Sigma_rt) of degree 4 at r = 1 for the fluid between the sphere and the cube of half side h"""
    kinds = ("ip", "if", "op", "of")
    sets = SETS[:nset]
    q = (np.arange(ng) + 0.5) / ng * h
    Y, Z = np.meshgrid(q, q)
    f = np.stack([np.full(Y.size, h), Y.ravel(), Z.ravel()], 1)
    mu, w = leg.leggauss(20)
    ph = (np.arange(40) + 0.5) * 2 * np.pi / 40
    s = np.stack([np.sqrt(1 - mu**2)[:, None] * np.cos(ph), np.sqrt(1 - mu**2)[:, None] * np.sin(ph), np.repeat(mu[:, None], 40, 1)], -1).reshape(-1, 3)
    face, ball, dg, e = [], [], [], 1e-4
    for l, d in sets:
        for k in kinds:
            sc = h ** -(l if k[0] == "i" else 0.0)
            c = lambda x: sc * lamb(l, d, x, k)  # noqa: E731,B023
            du = [(c(f + e * v) - c(f - e * v)) / (2 * e) for v in np.eye(3)]
            face.append(np.concatenate([c(f)[:, 0], h * (du[0][:, 1] + du[1][:, 0]), h * (du[0][:, 2] + du[2][:, 0])]))
            ball.append(c(s).ravel() * np.repeat(np.sqrt(np.repeat(w / 2 / 40, 40)), 3))
            dg.append(sc * degree4(k)[1] if l == 4 else np.zeros(2))
    A, C, S = np.array(face).T, np.array(ball).T, np.array(dg).T
    k4, g4 = solid(4, AX, s, 4)
    wq = np.repeat(np.sqrt(np.repeat(w / 2 / 40, 40)), 3)
    rhs = [((k4[:, None] * s).ravel() * wq), ((g4 - 4 * k4[:, None] * s).ravel() * wq)]
    U, sv, Vt = np.linalg.svd(C, full_matrices=True)
    rank = int((sv > 1e-9 * sv[0]).sum())
    null = Vt[rank:].T
    out, res = np.zeros((2, 2)), 0.0
    for j in (0, 1):
        x0 = np.linalg.lstsq(C, rhs[j], rcond=1e-10)[0]
        assert np.abs(C @ x0 - rhs[j]).max() < 1e-6
        x = x0 + null @ np.linalg.lstsq(A @ null, -A @ x0, rcond=1e-12)[0]
        out[:, j], res = S @ x, max(res, np.sqrt(np.mean((A @ x) ** 2)) / np.sqrt(np.mean((A @ x0) ** 2)))
    return out, res


IN, OUT = maps(("ip", "if")), maps(("op", "of"))


def shift(m, t, sigma, M):
    """change of c4; m, t: normal and tangential vapor flux at the interface times the viscosity"""
    d = (M - OUT) @ [m, t]
    du = -d[1] / (M[1, 1] * RV - IN[1, 1] * RL)
    return (d[0] + (M[0, 1] * RV - IN[0, 1] * RL) * du) / (18 * sigma)


if __name__ == "__main__":
    print("inside (39/4, -15; -3/4, 9), outside (-48/5, 12; 3/5, -9):\n", IN.round(4), "\n", OUT.round(4))
    for h in (8, 2.45):
        for n in (4, 6, 9):
            print("half side", h, "sets", n, *cell(h, n))
