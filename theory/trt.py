import numpy as np

E = np.array(
    [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)],
    float,
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
opp = [0, 3, 4, 1, 2, 7, 8, 5, 6]
P = np.eye(9)[opp]


def F_trt(k, tp, tm):
    wp, wm = 1 / tp, 1 / tm
    S = np.diag(np.exp(1j * E @ k))
    Sym = (np.eye(9) + P) / 2
    Anti = (np.eye(9) - P) / 2
    C = np.eye(9) - wp * Sym - wm * Anti  # post-collision linear part
    # f = S^{-1}(C f + wp*W rho + (1-wm/2)*3 W (e.F)) at steady state -> (S - C) f = wp W rho + (1-wm/2) 3 W e.F
    Minv = np.linalg.inv(S - C)
    b = Minv @ (wp * W)  # response to rho=1
    G = Minv @ ((1 - wm / 2) * 3 * W[:, None] * E)  # response to F (9x2)
    # momentum: E^T f + F/2 = 0
    A = E.T @ G + np.eye(2) / 2
    return -np.linalg.solve(A, E.T @ b)


def a4(k, tp, tm, n=32):
    th = np.arange(n) * 2 * np.pi / n
    g = [
        (
            F_trt(k * np.array([np.cos(a), np.sin(a)]), tp, tm)
            @ np.array([np.cos(a), np.sin(a)])
            / 1j
        ).real
        for a in th
    ]
    return 2 * np.mean(np.array(g) * np.cos(4 * th))


k = 0.5
for L in (0.1, 0.25):
    print("Lambda", L)
    for tp in (0.6, 0.8, 1.0, 1.5):
        tm = 0.5 + L / (tp - 0.5)
        print(
            f"  tau+={tp:.2f} tau-={tm:.3f}: a4={a4(k, tp, tm):.3e}  |F|-check {abs(F_trt(np.array([k, 0.2]), tp, tm)[0]):.6e}"
        )
print("BGK limit check tau=1:", a4(k, 1, 1))
