"""Measure bubbles (vapour inside): a4 of the bubble from the inverted density field (equimolar level), and the
fourfold outward mass flux from Stokes fits (vapour inside, liquid outside). Usage: bubble_measure.py FILE [...]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import an  # noqa: E402
for f in sys.argv[1:]:
    p = Path(f); L = int(p.name.split("_")[1][1:])
    a = an.load(str(p), L); rho = a[0]
    inv = rho.max() + rho.min() - rho
    m = an.measure(inv)
    sp = np.hypot(a[1], a[2]).max()
    print(f"{p.name}: Req {m['Req']:.3f} a4 {m['a4']:+.6f} a4R {m['a4'] * m['Req']:+.5f} a8 {m['a8']:+.1e} umax {sp:.4f} rin {rho[tuple(np.round(m['centre']).astype(int))]:.4f}")
