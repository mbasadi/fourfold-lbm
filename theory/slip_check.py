"""O(1) tangential state of the inner family (zero-shear members) vs the drop: slip and velocities by angle."""
import json, sys
import numpy as np
import curved
lam = float(sys.argv[1]); q = 2 * lam
S = json.load(open(f"../data/closure/curved_{lam}.json"))
ot = {round(o["Lambda"], 4): o for o in json.load(open("../data/closure/outer_tangential.json"))}[round(lam, 4)]
U4 = ot["ut_l_inf"]; slip4 = ot["ut_v_inf"] - ot["ut_l_inf"]
out = []
for deg in (5, 13, 21, 29, 37):
    x = min(S["rows"], key=lambda r: abs(np.degrees(r["theta"]) - deg)); th = x["theta"]
    cv = curved.Curved(th, lam, q=q)
    fs, r, J, err = cv.member2(th, Jn0=x["Jhat"], Ul=U4 * np.sin(4 * th))
    z1 = cv.ze1(fs, r); u = q * J / r; ut = fs.th @ u; un = fs.nh @ (q * J)
    zz = ((fs.z - z1) + cv.L / 2) % cv.L - cv.L / 2
    ul = ut[(zz > -16) & (zz < -10)].mean(); uv = ut[(zz > 10) & (zz < 16)].mean()
    rv = r[(zz > 10) & (zz < 16)].mean()
    out.append(dict(theta=th, ul=ul, uv=uv, slip=uv - ul, drop_slip=slip4 * np.sin(4 * th), rho_v=rv))
    print(f"Lambda {lam} theta {np.degrees(th):5.1f}: inner u_l {ul:+.5f} u_v {uv:+.5f} slip {uv-ul:+.5f} | drop slip {slip4*np.sin(4*th):+.5f} (u_l {U4*np.sin(4*th):+.5f})", flush=True)
json.dump(out, open(f"../data/closure/slip_check_{lam}.json", "w"), indent=1)
