import numpy as np
from scipy.optimize import curve_fit

t = np.array([0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.25, 1.50, 2.00])
y = np.array(
    [-0.0327, -0.0200, -0.0072, 0.0055, 0.0178, 0.0405, 0.0864, 0.1187, 0.1572]
)
L = (t - 0.5) ** 2


def rep(name, f, p0):
    p, c = curve_fit(f, t, y, p0=p0, maxfev=20000)
    r = y - f(t, *p)
    print(
        f"{name}: params {np.round(p, 4)} +- {np.round(np.sqrt(np.diag(c)), 4)}  rms {np.sqrt(np.mean(r**2)):.4f}  resid {np.round(r, 4)}"
    )
    return p


rep(
    "free c, 1/tau^k", lambda t, A, c, k: A * ((t - 0.5) ** 2 - c) / t**k, [0.3, 0.1, 2]
)
rep("c=1/10, 1/tau^k", lambda t, A, k: A * ((t - 0.5) ** 2 - 0.1) / t**k, [0.3, 2])
rep("c=1/12, 1/tau^k", lambda t, A, k: A * ((t - 0.5) ** 2 - 1 / 12) / t**k, [0.3, 2])
rep(
    "c=1/10 + offset",
    lambda t, A, k, b: b + A * ((t - 0.5) ** 2 - 0.1) / t**k,
    [0.3, 2, 0],
)
rep(
    "c=1/10, (L-0.1)/(1+bL)",
    lambda t, A, b: A * ((t - 0.5) ** 2 - 0.1) / (1 + b * (t - 0.5) ** 2),
    [0.3, 1],
)
# linear in Lambda near the zero: fit tau<=1 only
m = t <= 1.0
p = np.polyfit(L[m], y[m], 1)
print(
    f"linear in Lambda, tau<=1: slope {p[0]:.4f} intercept {p[1]:.4f} zero Lambda={-p[1] / p[0]:.4f} tau*={0.5 + np.sqrt(-p[1] / p[0]):.4f}"
)
p, cv = np.polyfit(L[m], y[m], 1, cov=True)
z = -p[1] / p[0]
J = np.array([p[1] / p[0] ** 2, -1 / p[0]])
sz = np.sqrt(J @ cv @ J)
print(f"  zero Lambda = {z:.4f} +- {sz:.4f} (theory 0.1000; magic third-order 0.0833)")
