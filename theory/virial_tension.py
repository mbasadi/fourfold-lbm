"""Asymptotic tension of each model: mean virial tension of axis-normal and diagonal flat steady states at Lambda = 1/4,
each averaged over sixteen lattice offsets (theory/tension_stencil.py). -> data/closure/virial_tension.json"""
import json
from pathlib import Path

from closure_predict import VARIANTS
from flat1d import force_stencil
from tension_stencil import sigma

out = {}
for name in ("G-5.0", "G-5.5", "G-5.8", "stencil6", "stencil8"):
    kw = VARIANTS[name]
    st = force_stencil(kw["stencil"])
    a, d = (sigma(n, 0.25, kw, st, positions=16) for n in ((1, 0), (1, 1)))
    out[name] = dict(sigma=round((a + d) / 2, 5), axis=a, diagonal=d)
    print(name, out[name], flush=True)
json.dump(out, open(Path(__file__).resolve().parents[1] / "data/closure/virial_tension.json", "w"), indent=1)
