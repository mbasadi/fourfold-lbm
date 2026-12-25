"""Large drops (and bubbles) of the G = -5.5 set with the lattice-offset term of Eq. (offset) removed from every run.
Each run's flux is corrected by its own predicted offset term dm (data/closure/terrace_linear*.json, no free
parameter), and its shape by da4 = -nu dm/sigma (Proposition 3). The scatter left over the four initial radii gives the
standard error of each mean, which is propagated to the intercepts of the linear and quadratic fits in 1/R.
-> data/closure/bigbox2_corrected.json, data/closure/bubbles_corrected.json"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "data/closure"
NU, SIG = 1 / 6, 0.0636
load = lambda f: json.load(open(D / f))  # noqa: E731


def fit(x, y, e, deg):
    """Unweighted polynomial fit in x; coefficients (constant, slope, ...) and standard errors propagated from e."""
    P = np.linalg.pinv(np.vander(x, deg + 1, increasing=True))
    return P @ y, np.sqrt((P**2) @ e**2)


def zero(lam, y, e=None, n=4000):
    def z(v):
        i = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        return np.nan if len(i) == 0 else lam[i[0]] * (lam[i[0] + 1] / lam[i[0]]) ** (-v[i[0]] / (v[i[0] + 1] - v[i[0]]))  # linear in ln Lambda
    r = np.random.default_rng(0)
    return z(y), (np.nanstd([z(y + e * r.normal(size=len(y))) for _ in range(n)]) if e is not None else None)


def summarize(terr, a4R_of):
    rows = []
    for lam in (0.125, 0.1667, 0.25, 0.35):
        tt = sorted([t for t in terr if t["Lambda"] == lam], key=lambda t: t["Rt"])
        R, a, ea, m, em, a_raw, m_raw, sdr, sdc, ed = ([] for _ in range(10))
        for t in tt:
            Rk, mk, dk, ak = np.array(t["R"]), np.array(t["m"]), np.array(t["pred"]), np.array(a4R_of(lam, t["Rt"]))
            ac = ak / Rk + NU * dk / SIG                      # a4 without the offset term
            n = len(Rk)
            R.append(Rk.mean()); a.append(ac.mean()); ea.append(ac.std(ddof=1) / np.sqrt(n))
            mc = mk - dk; m.append(mc.mean()); em.append(mc.std(ddof=1) / np.sqrt(n))
            ed.append((ac + NU * mc / SIG).std(ddof=1) / np.sqrt(n)); a_raw.append((ak / Rk).mean()); m_raw.append(mk.mean()); sdr.append(ak.std()); sdc.append((ac * Rk).std())
        R, a, ea, m, em, a_raw, m_raw, ed = map(np.array, (R, a, ea, m, em, a_raw, m_raw, ed))
        x = 1 / R; d = a + NU * m / SIG
        B_flux = [x["B"]["spline"] for x in load("closure2_quadrature.json")["G-5.5"] if abs(x["Lambda"] - lam) < 2e-3][0]
        r = dict(Lambda=lam, R=R.tolist(), a4R=(a * R).tolist(), a4R_se=(ea * R).tolist(), m=m.tolist(), m_se=em.tolist(),
                 sd_raw=sdr, sd_corr=sdc, sigma=SIG, m0_pred=-B_flux * SIG / NU, B_flux_pred=B_flux)
        for tag, deg in (("lin", 1), ("quad", 2)):
            for nm, y, e in (("B", a, ea), ("m0", m, em), ("res", d, ed)):
                c, s = fit(x, y, e, deg)
                r[f"{nm}_{tag}"], r[f"{nm}_{tag}_se"] = float(c[0]), float(s[0])
                r[f"{'A' if nm == 'B' else nm + '_slope'}_{tag}"], r[f"{'A' if nm == 'B' else nm + '_slope'}_{tag}_se"] = float(c[1]), float(s[1])
            r[f"B_{tag}_raw"] = float(fit(x, a_raw, ea, deg)[0][0]); r[f"m0_{tag}_raw"] = float(fit(x, m_raw, em, deg)[0][0])
        for deg in (1, 2):                                    # weighted fits, only to judge which order the data need
            for nm, y, e in (("a4", a, ea), ("m", m, em)):
                c = np.polyfit(x, y, deg, w=1 / e)
                r[f"chi2_{nm}_deg{deg}"] = float((((y - np.polyval(c, x)) / e) ** 2).sum())
        r["B_quad_no_R20"], r["m0_quad_no_R20"] = (float(np.polyfit(x[1:], y[1:], 2)[-1]) for y in (a, m))
        r["lin_resid_max"] = float(np.abs(a - np.polyval(np.polyfit(x, a, 1), x)).max())
        rows.append(r)
    return rows


if __name__ == "__main__":
    C = load("centres.json"); Pb = load("per_offset_bubbles.json")
    print("per-offset bubble keys:", list(Pb[0]))
    get = lambda S: (lambda lam, Rt: [x["a4R"] for x in sorted([x for x in S if x["Lambda"] == lam and x["Rt"] == Rt], key=lambda x: x["k"])])  # noqa: E731
    lam = np.array([0.125, 0.1667, 0.25, 0.35])
    for name, T, S, out in (("drops", "terrace_linear.json", C, "bigbox2_corrected.json"), ("bubbles", "terrace_linear_bubbles.json", Pb, "bubbles_corrected.json")):
        T = load(T)
        for t in T:
            if "m" not in t:
                t["m"] = ((np.array(t["m_in"]) + np.array(t["m_out"])) / 2).tolist()
        rows = summarize(T, get(S))
        print(name)
        for r in rows:
            f = lambda k: f"{r[k]*1e4:+6.2f}({r[k+'_se']*1e4:.2f})"  # noqa: E731
            print(f"{r['Lambda']:.4f} B lin {f('B_lin')} quad {f('B_quad')} [raw {r['B_lin_raw']*1e4:+.1f} {r['B_quad_raw']*1e4:+.1f}] flux {r['B_flux_pred']*1e4:+.1f} | m4 lin {f('m0_lin')} quad {f('m0_quad')}"
                  f" pred {r['m0_pred']*1e4:+.2f} | delta lin {f('res_lin')} quad {f('res_quad')} | A {r['A_lin']:.4f}({r['A_lin_se']:.4f}) quad {r['A_quad']:.4f}({r['A_quad_se']:.4f}) m1 {r['m0_slope_lin']:.4f} | linres {r['lin_resid_max']:.1e}"
                  f" sd {np.mean(r['sd_raw']):.4f}->{np.mean(r['sd_corr']):.4f}")
        print("chi2 a4 (deg 1, 2), m (deg 1, 2):", [round(sum(r[k] for r in rows), 1) for k in ("chi2_a4_deg1", "chi2_a4_deg2", "chi2_m_deg1", "chi2_m_deg2")], "dof 8, 4")
        print("quadratic without R = 20: B", [round(r["B_quad_no_R20"] * 1e4, 1) for r in rows], "m4", [round(r["m0_quad_no_R20"] * 1e4, 2) for r in rows])
        zs = {k: zero(lam, np.array([r[k] for r in rows]), np.array([r[k + "_se"] for r in rows])) for k in ("B_lin", "B_quad", "m0_lin", "m0_quad")}
        print("zeros", {k: (round(v[0], 4), round(v[1], 4)) for k, v in zs.items()})
        pr = np.array([r["m0_pred"] for r in rows]); bf = np.array([r["B_flux_pred"] for r in rows])
        for k, X in (("B_lin", bf), ("B_quad", bf), ("m0_lin", pr), ("m0_quad", pr)):
            s, b = np.polyfit(X, [r[k] for r in rows], 1); print(f"  {k} = {s:.3f} pred {b*1e4:+.2f}e-4")
        json.dump(dict(rows=rows, zeros={k: [float(x) for x in v] for k, v in zs.items()}), open(D / out, "w"), indent=1)
