"""Is the drop's 1/R vapour slip real? Tangential velocities on rings next to the interface (no Stokes model),
sin 4theta amplitude, extrapolated linearly to r = R from two windows, per drop radius; then vs 1/R.
Usage: slip_rings.py DIR LAMBDA [...]"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import an  # noqa: E402
TH = 2 * np.pi * np.arange(1440) / 1440
d = Path(sys.argv[1])
for lam in sys.argv[2:]:
    print(f"Lambda {lam}")
    rows = []
    for rt in (20, 30, 40, 60):
        vals = {}
        for k in range(4):
            L = 8 * rt
            a = an.load(str(d / f"ob_L{L}_R{rt}_k{k}_{lam}.bin"), L)
            rho, ux, uy = a[0], a[1], a[2]
            m = an.measure(rho); c, R = np.array(m["centre"]), m["Req"]
            for name, ds in (("v38", np.arange(3, 8.01, 0.5)), ("v512", np.arange(5, 12.01, 1.0)),
                             ("l38", -np.arange(3, 8.01, 0.5)), ("l512", -np.arange(5, 12.01, 1.0))):
                amps = []
                for dd in ds:
                    r = R + dd; yy, xx = c[0] + r * np.sin(TH), c[1] + r * np.cos(TH)
                    vx = map_coordinates(ux, [yy, xx], order=3, mode="grid-wrap"); vy = map_coordinates(uy, [yy, xx], order=3, mode="grid-wrap")
                    ut = -vx * np.sin(TH) + vy * np.cos(TH)
                    amps.append(2 * np.mean(ut * np.sin(4 * TH)))
                vals.setdefault(name, []).append(np.polyfit(ds, amps, 1)[1])
            vals.setdefault("R", []).append(R)
        rows.append({k2: np.mean(v) for k2, v in vals.items()})
        r_ = rows[-1]
        print(f"  R {r_['R']:.1f}: u_t,v at R  (3-8) {r_['v38']:+.4f} (5-12) {r_['v512']:+.4f} | u_t,l (3-8) {r_['l38']:+.4f} (5-12) {r_['l512']:+.4f}"
              f" | slip (3-8) {r_['v38'] - r_['l38']:+.4f} (5-12) {r_['v512'] - r_['l512']:+.4f}", flush=True)
    R = np.array([x["R"] for x in rows])
    for w in ("38", "512"):
        s = np.array([x["v" + w] - x["l" + w] for x in rows])
        b, a = np.polyfit(1 / R, s, 1)
        print(f"  window {w}: slip = {a:+.4f} {b:+.4f}/R  (Stokes fits: O(1) and 1/R parts from outer_tangential.json)")
