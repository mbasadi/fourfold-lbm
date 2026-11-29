"""Summary of the inner problem with the drop's tangential state (data/closure/curved2_<Lambda>.json):
m1 = q [K (rho_l1 - Gamma)]_4 (zero mean), side fluxes m1_l,v = m1 + q [dJ_l,v]_4, and
A = -nu m1/sigma - Z4/sigma (Z4: data/closure/flux_moment_*.json), compared with the drops
(Stokes fits: data/closure/stokes_sides.json, bigbox2_summary.json). Writes data/closure/curved2_summary.json."""
import glob, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
NU, SIG = 1 / 6, 0.059

def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]])
    o = np.argsort(t); return t[o], w[o]

def avg(th, v):
    t, w = ext(th, v); g = np.linspace(0, np.pi / 4, 4001); return np.trapezoid(np.interp(g, t, w), g) / (np.pi / 4)

def amp4(th, v):
    t, w = ext(th, v); g = np.linspace(0, np.pi / 4, 4001); return 2 * np.trapezoid(np.interp(g, t, w) * np.cos(4 * g), g) / (np.pi / 4)

Z = {}
for f in glob.glob(str(ROOT / "data/closure/flux_moment_*.json")):
    for x in json.load(open(f)): Z[round(x["Lambda"], 4)] = x["M4"]
st = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/stokes_sides.json"))}
big = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/bigbox2_summary.json"))}
out = []
for f in sorted(glob.glob(str(ROOT / "data/closure/curved2_0.*.json"))):
    S = json.load(open(f)); lam = S["Lambda"]; q = 2 * lam; L4 = round(lam, 4)
    rows = S["rows"]
    th = np.array([x["theta"] for x in rows]); K = np.array([x["K"] for x in rows]); G = np.array([x["Gamma"] for x in rows])
    rl1 = avg(th, K * G) / avg(th, K)
    m1 = q * amp4(th, K * (rl1 - G))
    m1_l = m1 + q * amp4(th, np.array([x["dJ_l"] for x in rows]))
    m1_v = m1 + q * amp4(th, np.array([x["dJ_v"] for x in rows]))
    # vapour-pressure form: J1 = K (p_v1 - pi(theta)) / c_l^2, p_v1 from the drops (rings), zero mean flux
    cl2 = 1 / 3 - 5.5 / 3 * (1 - np.exp(-2.2477)) * np.exp(-2.2477)
    t_, _ = ext(th, th); g = np.linspace(0, np.pi / 4, 4001)
    exf = lambda v: np.interp(g, *ext(th, v))  # noqa: E731
    Kg, pig = exf(K), exf(np.array([x["dp_v"] for x in rows]))
    DL = {round(x["Lambda"], 4): x for x in json.load(open(ROOT / "data/closure/drop_local.json"))}
    pv = np.interp(g, np.radians(DL[L4]["theta_deg"]), DL[L4]["pv1"]) if L4 in DL else 0 * g
    fpv = Kg * (pv - pig); fpv = fpv - np.trapezoid(fpv, g) / np.trapezoid(Kg, g) * Kg
    m1_pv = q * 2 * np.trapezoid(fpv * np.cos(4 * g), g) / (np.pi / 4) / cl2
    A_pred = -NU * m1_pv / SIG - Z[L4] / SIG
    cm = ROOT / f"data/closure/cmoment_{lam}.json"
    if cm.exists():
        CM = json.load(open(cm))["rows"]
        thm = np.array([x["theta"] for x in CM])
        Z4c = amp4(thm, np.array([x["M"] for x in CM]))
        Z4s = amp4(thm, np.array([x["M_static"] for x in CM]))
        A_pred = -NU * m1_pv / SIG - Z4c / SIG
        print(f"   layer moment (continuous states): drop-like Z4 {Z4c:+.5f} (A_layer {-Z4c / SIG:+.4f}), static Z4 {Z4s:+.5f}, "
              f"earlier lattice-orientation value {Z[L4]:+.5f}")
    b = big.get(L4); A_meas = b["A_lin"] if b and "A_lin" in b else None
    r = dict(Lambda=lam, m1_vapour_form=m1_pv, rho_l1=rl1, m1=m1, m1_l=m1_l, m1_v=m1_v, A_flux=-NU * m1 / SIG, A_layer=-Z[L4] / SIG, A_pred=A_pred,
             stokes_m1_l=st[L4]["m1_l"] if L4 in st else None, stokes_m1_v=st[L4]["m1_v"] if L4 in st else None, A_meas=A_meas)
    out.append(r)
    print(f"Lambda {lam}: m1 (vapour-pressure form) {m1_pv:+.4f} vs Stokes {np.polyfit(1/np.array(big[L4]['R']), np.array(big[L4]['m']), 1)[0] if L4 in big and 'm' in big[L4] else float('nan'):+.4f}; A pred {A_pred:+.4f} | liquid-density form m1 {m1:+.4f} (liquid side {m1_l:+.4f}, vapour side {m1_v:+.4f}) | Stokes: liquid "
          f"{r['stokes_m1_l'] if r['stokes_m1_l'] is not None else float('nan'):+.4f} vapour {r['stokes_m1_v'] if r['stokes_m1_v'] is not None else float('nan'):+.4f} "
          f"| A layer {r['A_layer']:+.4f} (measured {A_meas if A_meas is not None else float('nan'):+.4f})")
json.dump(out, open(ROOT / "data/closure/curved2_summary.json", "w"), indent=1)
