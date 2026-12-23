import numpy as np

E = np.array(
    [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)],
    float,
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)


def exactF(k, tau):
    om = 1 / tau
    D = 1j * E @ k
    K = 1 / (np.exp(D) - 1 + om)
    b = (W * om * K) @ E
    A = np.einsum("i,ia,ib->ab", W * (1 - om / 2) * 3 * K, E, E) + np.eye(2) / 2
    return -np.linalg.solve(A, b)


def pred(k, tau, order5=True):
    D = 1j * E @ k
    M = lambda n: (W * D**n) @ E
    L = (tau - 0.5) ** 2
    g = 1j * k
    lap = -k @ k
    p = g / 3 - M(3) / 12
    if order5:
        p = p + L / 36 * g * lap**2 - (L - 0.1) / 12 * M(5)
    return p


if __name__ == "__main__":
    for tau in (0.7, 0.8162, 1.0, 1.5):
        for th in (0.3,):
            r = []
            for e in (0.04, 0.02, 0.01):
                k = e * np.array([np.cos(th), np.sin(th)])
                r.append(np.linalg.norm(exactF(k, tau) - pred(k, tau)))
            r3 = [
                np.linalg.norm(
                    exactF(e * np.array([np.cos(th), np.sin(th)]), tau)
                    - pred(e * np.array([np.cos(th), np.sin(th)]), tau, False)
                )
                for e in (0.04, 0.02, 0.01)
            ]
            print(
                f"tau={tau}: resid with O5 terms {r}, slope {np.log2(r[0] / r[1]):.2f},{np.log2(r[1] / r[2]):.2f};  without: slope {np.log2(r3[0] / r3[1]):.2f}"
            )
