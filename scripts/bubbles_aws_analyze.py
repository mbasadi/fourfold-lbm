"""AWS bubble set (s3 .../bubbles/out, 64 runs): per Lambda and R (four initial radii) a4 R, Stokes fluxes inside
(vapour) and outside (liquid), liquid velocity, liquid pressure, identity residual; linear fits; comparison with drops
(bigbox2_summary.json) and with the predictions (B_b = -B_d, layer +|Z4|/sigma, structured flux fit with alpha_b = 0.6 alpha).
Usage: bubbles_aws_analyze.py DIR -> data/closure/bubbles_aws.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory")); sys.path.insert(0, str(ROOT / "analysis"))
import an, drop_diagnostics as dd, interface_stress as ist  # noqa: E402
orig = an.measure
dd.an.measure = lambda rho, *a, **k: orig(rho.max() + rho.min() - rho, *a, **k)
NU, SIG, RHO_L = 1 / 6, 0.059, 2.2477
D = Path(sys.argv[1])
big = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/bigbox2_summary.json"))}
fp = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/feedback_predict.json"))}
out = []
for lam in ("0.125", "0.1667", "0.25", "0.35"):
    L4 = round(float(lam), 4); rows = []
    for Rt in (20, 30, 40, 60):
        acc = []
        for k in range(4):
            f = D / f"bub_L{8 * Rt}_R{Rt}_k{k}_{lam}.bin"
            m, t = dd.analyse(str(f), 8 * Rt, -5.5); R = m["Req"]; r, rho, p4, jr4, ut4 = t[:, 0], t[:, 1], t[:, 3], t[:, 4], t[:, 5]
            res = {}
            for name, sel, pw in (("in", (r >= 4) & (r <= R - 5), (4, 6)), ("out", (r >= R + 5) & (r <= R + 14), (-4, -2))):
                c, rel = ist.fit_phase(r[sel], jr4[sel] / rho[sel], ut4[sel], pw); rb = rho[sel].mean(); mu = rb * NU
                res[name] = dict(m=rb * ist.at(c, pw, R, mu, 0), V=ist.at(c, pw, R, mu, 1), fit=rel)
            sel = (r >= R + 6) & (r <= R + 40); cv = np.linalg.lstsq(r[sel, None] ** -4.0, p4[sel], rcond=None)[0][0]
            mavg = (res["in"]["m"] + res["out"]["m"]) / 2
            acc.append(dict(R=R, a4R=m["a4"] * R, m_in=res["in"]["m"], m_out=res["out"]["m"], m=mavg, V_liq=res["out"]["V"], V_vap=res["in"]["V"],
                            Rp4_liq=cv * R**-3, fit_in=res["in"]["fit"], fit_out=res["out"]["fit"], layer=m["a4"] * R + NU * R * mavg / SIG))
        row = {k2: float(np.mean([x[k2] for x in acc])) for k2 in acc[0]}
        row["a4R_sd"] = float(np.std([x["a4R"] for x in acc]))
        rows.append(row)
    R = np.array([x["R"] for x in rows]); col = lambda k2: np.array([x[k2] for x in rows])  # noqa: E731
    Bb, Ab = np.polyfit(R, col("a4R"), 1)
    b = big[L4]; Bd, Ad = b["B_lin"], b["A_lin"]
    f = fp[L4]; al = f["alpha"]; m4d = -f["B_closure"] * SIG / NU; layer_pred = -(f["A_asym"] + NU * f["m1_asym"] / SIG)
    lin = np.polyfit(1 / R, col("m"), 1)
    z = col("m") - 0.6 * al * (col("m_out") - RHO_L * col("V_liq")) / R
    fz = np.polyfit(1 / R, z, 1)
    res = dict(Lambda=L4, rows=rows, B_bubble=Bb, A_bubble=Ab, B_drop_fit=Bd, A_drop_fit=Ad, B_drop_closure=f["B_closure"],
               m4_lin=lin[1], m1_lin=lin[0], m4_struct=fz[1], m1G_struct=fz[0], m4_pred=-m4d, layer_pred=layer_pred)
    out.append(res)
    print(f"Lambda {lam}:")
    for x in rows:
        print(f"   R {x['R']:5.1f}: a4R {x['a4R']:+.4f} (sd {x['a4R_sd']:.4f})  R m {x['R'] * x['m']:+.4f} (in {x['m_in']:+.2e} out {x['m_out']:+.2e})  "
              f"V_liq {x['V_liq']:+.5f} slip {x['V_vap'] - x['V_liq']:+.4f}  R p4,l {x['Rp4_liq']:+.5f} [6mu(U-V) {6 * RHO_L * NU * (x['m_out'] / RHO_L - x['V_liq']):+.5f}]  "
              f"layer {x['layer']:+.4f} (pred {layer_pred:+.4f})")
    print(f"   a4R linear fit: B {Bb * 1e4:+.1f}e-4  A {Ab:+.4f}   | drops: B {Bd * 1e4:+.1f}e-4 (closure {f['B_closure'] * 1e4:+.1f}e-4)  A {Ad:+.4f}")
    print(f"   flux: plain m4 {lin[1] * 1e4:+.2f}e-4, m1 {lin[0]:+.4f}; structured (alpha_b {0.6 * al:.2f}) m4 {fz[1] * 1e4:+.2f}e-4, m1_Gamma {fz[0]:+.4f}; predicted m4 {-m4d * 1e4:+.2f}e-4")
json.dump(out, open(ROOT / "data/closure/bubbles_aws.json", "w"), indent=1)
