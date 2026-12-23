"""Is the outer vapour flow Stokes? On the drops: fourfold parts (cos 4theta radial, sin 4theta tangential) of the
inertial force rho (u.grad) u, the viscous force div(rho nu (grad u + grad u^T)) and the pressure gradient (EOS),
averaged over annuli next to the interface in each phase. Usage: inertia_check.py DIR LAMBDA"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import an  # noqa: E402
G = -5.5; NU = 1 / 6
d, lam = Path(sys.argv[1]), sys.argv[2]
TH = 2 * np.pi * np.arange(720) / 720
def grad(f):  # periodic central differences, axis 0 = y, axis 1 = x
    return (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / 2, (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / 2
for rt in (20, 40, 60):
    acc = []
    for k in range(4):
        L = 8 * rt
        a = an.load(str(d / f"ob_L{L}_R{rt}_k{k}_{lam}.bin"), L)
        rho, ux, uy = a[0], a[1], a[2]
        m = an.measure(rho); c, R = np.array(m["centre"]), m["Req"]
        p = rho / 3 + G * (1 - np.exp(-rho)) ** 2 / 6
        uxx, uxy = grad(ux); uyx, uyy = grad(uy)
        inx = rho * (ux * uxx + uy * uxy); iny = rho * (ux * uyx + uy * uyy)
        mu = rho * NU
        sxx, syy, sxy = 2 * mu * uxx, 2 * mu * uyy, mu * (uxy + uyx)
        vx = grad(sxx)[0] + grad(sxy)[1]; vy = grad(sxy)[0] + grad(syy)[1]
        px, py = grad(p)
        res = {}
        for side, ds in (("v", np.arange(5, 15.01, 1.0)), ("l", -np.arange(5, 15.01, 1.0))):
            vals = {k2: [] for k2 in ("in_r", "in_t", "vi_r", "vi_t", "pg_r", "pg_t")}
            for dd in ds:
                r = R + dd; yy, xx = c[0] + r * np.sin(TH), c[1] + r * np.cos(TH)
                f = lambda F: map_coordinates(F, [yy, xx], order=1, mode="grid-wrap")  # noqa: E731
                for name, (Fx, Fy) in (("in", (inx, iny)), ("vi", (vx, vy)), ("pg", (px, py))):
                    Fr = f(Fx) * np.cos(TH) + f(Fy) * np.sin(TH); Ft = -f(Fx) * np.sin(TH) + f(Fy) * np.cos(TH)
                    vals[name + "_r"].append(2 * np.mean(Fr * np.cos(4 * TH)))
                    vals[name + "_t"].append(2 * np.mean(Ft * np.sin(4 * TH)))
            res[side] = {k2: np.mean(v) for k2, v in vals.items()}
        acc.append(res)
    print(f"R {rt}:")
    for side in ("l", "v"):
        mean = {k2: np.mean([x[side][k2] for x in acc]) for k2 in acc[0][side]}
        print(f"   {side}: tangential (sin4): inertia {mean['in_t']:+.2e} viscous {mean['vi_t']:+.2e} pressure-grad {mean['pg_t']:+.2e} | "
              f"radial (cos4): inertia {mean['in_r']:+.2e} viscous {mean['vi_r']:+.2e} pressure-grad {mean['pg_r']:+.2e}", flush=True)
