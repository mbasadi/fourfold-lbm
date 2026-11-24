import numpy as np
from check_num import exactF
from scipy.optimize import brentq

t = np.array([0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.25, 1.50, 2.00])
y = np.array(
    [-0.0327, -0.0200, -0.0072, 0.0055, 0.0178, 0.0405, 0.0864, 0.1187, 0.1572]
)


def a4(k, tau, n=64):
    th = np.arange(n) * 2 * np.pi / n
    g = np.array(
        [
            (
                exactF(k * np.array([np.cos(a), np.sin(a)]), tau)
                @ np.array([np.cos(a), np.sin(a)])
                / (1j)
            ).real
            for a in th
        ]
    )
    return 2 * np.mean(g * np.cos(4 * th))


for k in (0.05, 0.3, 0.5, 0.7, 0.9):
    z = brentq(lambda s, k=k: a4(k, s), 0.6, 1.2)
    v = np.array([a4(k, s) for s in t])
    s = (v @ y) / (v @ v)
    r = y - s * v
    print(
        f"k={k}: zero tau*={z:.4f} (Lambda={(z - 0.5) ** 2:.4f}); one-parameter scale fit to data rms={np.sqrt(np.mean(r**2)):.4f}; ratio a4(2)/a4(1) = {a4(k, 2) / a4(k, 1):.2f} (data {0.1572 / 0.0405:.2f})"
    )
