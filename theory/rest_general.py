"""Rest states without the flat-interface assumption (Proposition 2): for an arbitrary force field on a periodic D2Q9 or
D3Q19 lattice, which density modes rho(k) can be at rest?

After eliminating the force, the rest conditions leave rho(k) S(k) = 0 with the Schur complement S(k) >= 0. The claim is
S(k) = 0 only if cos(k_a/2) != 0 for every a and sin(k_a/2) != 0 for at most one a, so that every rest density is a sum
of functions of one coordinate each, f(x) + h(y) [+ g(z)]. Checked on every wave vector of a periodic lattice, for
Lambda = 0.01 ... 10. Also prints how far a drop is from such a sum."""
import itertools

import numpy as np

E2 = [e for e in itertools.product((-1, 0, 1), repeat=2)]
W2 = [{0: 4 / 9, 1: 1 / 9, 2: 1 / 36}[sum(map(abs, e))] for e in E2]
E3 = [e for e in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, e)) < 3]
W3 = [{0: 1 / 3, 1: 1 / 18, 2: 1 / 36}[sum(map(abs, e))] for e in E3]


def scan(E, W, n, lam):
    E, W = np.array(E, float), np.array(W)
    on, off = 0.0, np.inf
    for j in itertools.product(range(n), repeat=E.shape[1]):
        a = E @ (np.pi * np.array(j) / n)  # k.e/2
        c, s = np.cos(a), np.sin(a)
        c[abs(c) < 1e-13] = 0
        s[abs(s) < 1e-13] = 0
        h = W / (c**2 + 4 * lam * s**2)
        A, b = (np.sqrt(h) * c)[:, None] * E, np.sqrt(h) * s
        S = ((A @ np.linalg.lstsq(A, b, rcond=1e-10)[0] - b) ** 2).sum()
        k = np.array(j)
        if (k > 0).sum() <= 1 and not (2 * k == n).any():
            on = max(on, S)
        else:
            off = min(off, S / (b @ b))
    return on, off


if __name__ == "__main__":
    for name, E, W, n in (("D2Q9", E2, W2, 48), ("D3Q19", E3, W3, 16)):
        for lam in (0.01, 0.1, 0.25, 1.0, 10.0):
            on, off = scan(E, W, n, lam)
            print(f"{name} {n}^d Lambda {lam:5.2f}: largest S on the allowed set {on:.1e}, smallest relative S off it {off:.1e}")
    x, y = np.meshgrid(np.arange(96) - 48, np.arange(96) - 48)
    r = 0.5 * (2.25 + 0.056) - 0.5 * (2.25 - 0.056) * np.tanh((np.hypot(x, y) - 20) / 1.4)
    d = r - r.mean(0, keepdims=True) - r.mean(1, keepdims=True) + r.mean()
    print(f"drop R = 20 in 96^2: best sum f(x) + h(y) misses it by up to {np.abs(d).max():.2f} (rho_l - rho_v = 2.19)")
