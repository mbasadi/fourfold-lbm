"""Static axis interfaces at every lattice offset (exact, theory/flat1d.py): liquid density rho*(s) and vapour density
of the static state as a function of the offset s = frac(X_e) of the equimolar surface (liquid on the low-x side, as on
the +x side of a drop centred on a node). Harmonics g_m of g(s) = rho*(s) - <rho*>.  -> data/closure/axis_band.json
Usage: axis_band.py [G]  (G = -5.0 or -5.8 -> data/closure/axis_band_G<G>.json)"""
import json
import sys
from pathlib import Path
import numpy as np
from flat1d import RHO_L, RHO_V, Flat

n, c = 64, 32
G = sys.argv[1] if len(sys.argv) > 1 else None
if G:
    RHO_L, RHO_V = {"-5.0": (1.888335, 0.119346), "-5.8": (2.449582, 0.031463)}[G]
fl = Flat((1, 0), n, 0.25, None, g=float(G), rho_l=RHO_L, rho_v=RHO_V) if G else Flat((1, 0), n, 0.25, None)
x = np.arange(n)
r = RHO_V + (RHO_L - RHO_V) * 0.5 * (np.tanh((x - c + 15.6) / 1.4) - np.tanh((x - c - 15.6) / 1.4))
J = np.zeros((2, n))
m0 = r.sum(); rows = []
for t in np.linspace(0, 1.0, 81):
    r, J, res = fl.solve(r0=r, J0=J, mass=m0 + t * 2 * (RHO_L - RHO_V))
    rl, rv = r[c - 4:c + 5].mean(), np.r_[r[:5], r[-4:]].mean()
    w = (r.sum() - rv * n) / (2 * (rl - rv))          # half-width of the liquid slab (lattice-sum equimolar)
    rows.append(dict(t=float(t), res=float(res), rho_l=float(rl), rho_v=float(rv), Xe=float(c + w), s=float((c + w) % 1),
                     Jmax=float(np.abs(J).max()), flat_l=float(np.ptp(r[c - 4:c + 5]))))
s = np.array([x["s"] for x in rows]); rl = np.array([x["rho_l"] for x in rows]); rv = np.array([x["rho_v"] for x in rows])
ok = np.array([x["res"] < 1e-9 for x in rows])
print(f"failures {np.sum(~ok)}; max |J| {max(x['Jmax'] for x in rows):.1e}; liquid plateau flatness {max(x['flat_l'] for x in rows):.1e}")
o = np.argsort(s[ok]); S, L, V = s[ok][o], rl[ok][o], rv[ok][o]
# uniform-in-s average and harmonics (periodic interpolation on a fine grid)
sg = np.linspace(0, 1, 2048, endpoint=False)
Lg = np.interp(sg, np.r_[S - 1, S, S + 1], np.r_[L, L, L]); Vg = np.interp(sg, np.r_[S - 1, S, S + 1], np.r_[V, V, V])
gm = np.fft.fft(Lg - Lg.mean()) / len(sg); hm = np.fft.fft(Vg - Vg.mean()) / len(sg)
print(f"rho*: mean {Lg.mean():.7f}, range [{Lg.min():.7f}, {Lg.max():.7f}]; rho_v mean {Vg.mean():.7f} range [{Vg.min():.7f}, {Vg.max():.7f}]")
for m in range(1, 9):
    print(f"  m={m}: g_m = {gm[m].real:+.3e} {gm[m].imag:+.3e}i  |g_m| {abs(gm[m]):.3e}   vapour |h_m| {abs(hm[m]):.3e}")
for x in rows[::8]:
    print(f"  t {x['t']:.3f} s {x['s']:.4f} rho_l {x['rho_l']:.7f} rho_v {x['rho_v']:.7f} res {x['res']:.0e}")
json.dump(dict(rows=rows, mean_l=float(Lg.mean()), mean_v=float(Vg.mean()),
               g=[[float(gm[m].real), float(gm[m].imag)] for m in range(0, 17)],
               h=[[float(hm[m].real), float(hm[m].imag)] for m in range(0, 17)]),
          open(Path(__file__).resolve().parents[1] / f"data/closure/axis_band{'_G' + G if G else ''}.json", "w"), indent=1)
