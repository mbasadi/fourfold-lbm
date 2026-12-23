"""Consequences for finite-R combinations of the radius-dependent Laplace coefficient sigma(R) = sigma_inf + c/R
(c from data/closure/laplace_large.json; drops c < 0, bubbles c > 0) around the asymptotic
tension sigma_inf = 0.0636, on the drops and bubbles with the lattice-offset term removed (bigbox2_corrected.json,
bubbles_corrected.json). The bubble rows still take V_liq etc. from bubbles_aws.json.
-> data/closure/sigma_update.json"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
NU, S0, SI = 1 / 6, 0.0636, 0.0636  # every input is now at 0.0636
f = S0 / SI
LL = {(x["kind"], round(x["Lambda"], 4)): x for x in json.load(open(D / "laplace_large.json"))}
bb = {round(x["Lambda"], 4): x for x in json.load(open(D / "bigbox2_corrected.json"))["rows"]}
fp = {round(x["Lambda"], 4): x for x in json.load(open(D / "feedback_predict.json"))}
ba = {round(x["Lambda"], 4): x for x in json.load(open(D / "bubbles_aws.json"))}
bc = {round(x["Lambda"], 4): x for x in json.load(open(D / "bubbles_corrected.json"))["rows"]}
ca = {round(x["Lambda"], 4): x for x in json.load(open(D / "closed_A.json"))}
out = {"factor": f}
print(f"factor sigma_0/sigma_inf = {f:.4f}")
for L in sorted(bb):
    b, p, u, c = bb[L], fp[L], ba[L], ca[L]
    cd, cb = LL[("ob", L)]["slope"], LL[("bub", L)]["slope"]
    R, a4R, m = map(np.array, (b["R"], b["a4R"], b["m"]))
    sR = SI + cd / R
    comb = a4R / R + NU * m / sR                          # a4 + nu m / sigma(R)
    dlin, dquad = np.polyfit(1 / R, comb, 1)[-1], np.polyfit(1 / R, comb, 2)[-1]
    lay60 = R[-1] * comb[-1]
    lay_ext = np.polyfit(1 / R, R * comb, 1)  # R(a4 + nu m/sigma) = layer + O(1)*R -> fit with O(1) part zero: use mean of slope form
    layer0 = np.mean(R * comb - R * 0)  # not used
    # extrapolation with the O(1) part set to zero: R comb = Lr + Ls / R
    Lr = np.polyfit(1 / R, R * comb, 1)[-1]
    Bcl = p["B_closure"] * f
    Rb, a4b, mb = (np.array(bc[L][k]) for k in ("R", "a4R", "m"))
    sRb = SI + cb / Rb; layb60 = a4b[-1] + NU * Rb[-1] * mb[-1] / sRb[-1]
    a4R_BR = a4R - Bcl * R
    o = dict(Lambda=L, B_closure=Bcl, B_flux_pred=b["B_flux_pred"] * f, delta_lin=dlin, delta_quad=dquad, layer_R60=lay60, layer_extrap=Lr,
             Z4_over_sigma=-(p["A_asym"] + NU * p["m1_asym"] / S0) * f, numl1_over_sigma=-NU * p["m1_asym"] / SI, A_inf=p["A_asym"] * f,
             A_closed=c["A_closed"] * f, bubble_layer_R60=layb60, a4R_minus_BR=a4R_BR.tolist())
    out[str(L)] = o
    print(f"Lambda {L}: B_cl {Bcl * 1e4:+.1f}e-4 (was {p['B_closure'] * 1e4:+.1f}); B_flux {o['B_flux_pred'] * 1e4:+.1f} (was {b['B_flux_pred'] * 1e4:+.1f}); "
          f"delta lin/quad {dlin * 1e4:+.1f}/{dquad * 1e4:+.1f}e-4 (was {b['res_lin'] * 1e4:+.1f}/{b['res_quad'] * 1e4:+.1f}); layer R60 {lay60:+.4f}, extrap {Lr:+.4f}; "
          f"-Z4/sigma {o['Z4_over_sigma']:+.4f}; -nu m1/sigma {o['numl1_over_sigma']:+.4f}; A_inf {o['A_inf']:+.4f}, closed {o['A_closed']:+.4f}; "
          f"bubble layer R60 {layb60:+.4f} (pred +Z4/sigma {-o['Z4_over_sigma']:+.4f}); a4R-B_cl R {np.round(a4R_BR, 4)}")
json.dump(out, open(D / "sigma_update.json", "w"), indent=1)
