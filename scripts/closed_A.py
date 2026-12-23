"""Fully closed asymptotic displacement: A_inf = -nu m1/sigma - Z4/sigma with m1 = m1_Gamma + alpha (rho_l V0 + m4),
V0 from the order-one outer flow driven by flat-state slip and tension anisotropy (theory/o1_outer.py), instead of
the drops. Also the structured-fit values (scripts/structured_fit.py). -> data/closure/closed_A.json"""
import json
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data/closure"
NU, SIG, RHO_L = 1 / 6, 0.0636, 2.2477
fp = {round(x["Lambda"], 4): x for x in json.load(open(D / "feedback_predict.json"))}
o1 = {round(x["Lambda"], 4): x for x in json.load(open(D / "o1_outer.json"))}
sf = {round(x["Lambda"], 4): x for x in json.load(open(D / "structured_fit.json"))}
out = []
for L4 in sorted(fp):
    f, o, s = fp[L4], o1[L4], sf[L4]
    layer = f["A_asym"] + NU * f["m1_asym"] / SIG
    m4 = -f["B_closure"] * SIG / NU
    V0p, V0d = o["pred"]["V_l"], o["drop"]["V_l"]
    m1_closed = f["m1_Gamma"] + f["alpha"] * (RHO_L * V0p + m4)
    A_closed = -NU * m1_closed / SIG + layer
    m1_sf = s["m1G_z"] + f["alpha"] * (RHO_L * V0d + s["m4_z"])
    A_sf = -NU * m1_sf / SIG + layer
    r = dict(Lambda=L4, V0_pred=V0p, V0_drop=V0d, m1_closed=m1_closed, A_closed=A_closed, A_drop_V=f["A_asym"], A_structured_fit=A_sf,
             B_closure=f["B_closure"], B_structured_fit=-NU * s["m4_z"] / SIG, B_linear_fit=-NU * s["m4_linear"] / SIG)
    out.append(r)
    print(f"Lambda {L4}: V0 pred {V0p:+.5f} (drop {V0d:+.5f}); m1 closed {m1_closed:+.4f}; A_inf closed {A_closed:+.4f}, with drop V0 {f['A_asym']:+.4f}, "
          f"from structured fit {A_sf:+.4f} | B: closure {r['B_closure']*1e4:+.1f}e-4, structured fit {r['B_structured_fit']*1e4:+.1f}e-4, linear fit {r['B_linear_fit']*1e4:+.1f}e-4")
json.dump(out, open(D / "closed_A.json", "w"), indent=1)
