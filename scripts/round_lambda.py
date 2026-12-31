"""Lambda at which a drop is round (a4 = 0 on the density contour) against its radius, for three interaction strengths.
Lines: theory, a4(R) = B_flux + a4^(1)(R) - a4^(1)(infinity), with the contour term of theory/round_drop.py, the contour read from the values at the lattice nodes as on
the drops (on_nodes). Symbols: drops; the difference between drops and
theory is interpolated in ln Lambda between the simulated values.
round_lambda.py compute -> data/closure/round_lambda.json; round_lambda.py contour -> data/closure/contour_term.json (contour minus equimolar surface, theory
and drops of Table II, and its part in the bias of the linear fits);  round_lambda.py -> manuscript/figs/round_lambda.pdf"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "theory"), str(ROOT / "scripts")]
D = ROOT / "data/closure"
LAMS = {"G-5.0": (0.0625, 0.1, 0.125, 1 / 6), "G-5.5": (0.0625, 0.125, 1 / 6, 0.25), "G-5.8": (0.0625, 1 / 6, 0.25, 0.35)}
RS, LIM = (14.0, 16.0, 20.0, 25.0, 30.0, 40.0, 60.0, 90.0, 140.0), (60.0, 90.0, 140.0, 220.0, 340.0)
near = lambda a, b: abs(a - b) < 2e-3  # noqa: E731


def one(a):
    from round_drop import drop

    o = drop(*a, tries=1 if a[2] > 200 else 3, nodes=a[2] < 150)
    print(a, o["a4"], flush=True)
    return o


def compute():
    stored = [q for q in json.load(open(D / "round_drop.json")) if "limit" in q]
    jobs = [(G, x, R) for G, L in LAMS.items() for x in L for R in RS]
    need = [(G, x) for G, L in LAMS.items() for x in L if not any(q["model"] == G and near(q["Lambda"], x) for q in stored)]
    jobs += [(G, x, R) for G, x in need for R in LIM if R not in RS]
    with ProcessPoolExecutor(1) as ex:
        res = dict(zip(jobs, ex.map(one, jobs)))
    out = []
    for G, L in LAMS.items():
        for x in L:
            q = [q for q in stored if q["model"] == G and near(q["Lambda"], x)]
            v = np.array([(1 / res[G, x, R]["R"], res[G, x, R]["a4"]) for R in LIM]) if not q else None
            lim = q[0]["limit"]["a4"][0] if q else float(np.polyfit(v[:, 0], v[:, 1], 3)[-1])
            B = [r["B"]["spline"] for r in json.load(open(D / "closure2_quadrature.json"))[G] if near(r["Lambda"], x)][0]
            out.append(dict(model=G, Lambda=x, B=B, limit=lim, R=[res[G, x, R]["R"] for R in RS], a4=[res[G, x, R]["a4"] for R in RS], contour=[res[G, x, R]["contour"] + res[G, x, R]["nodes"] for R in RS]))
    json.dump(out, open(D / "round_lambda.json", "w"), indent=1)


def root(x, y):
    r = CubicSpline(x, y).roots(extrapolate=False)
    return float(np.exp(r[0])) if len(r) else float("nan")


def theory(T, G, R):
    """a4 of the contour at radius R for the Lambda of the table: spline in 1/R"""
    v = sorted((o for o in T if o["model"] == G), key=lambda o: o["Lambda"])
    y = [float(CubicSpline(1 / np.array(o["R"][::-1]), np.array(o["contour"][::-1]) - o["limit"] + o["B"])(1 / R)) for o in v]
    return np.log([o["Lambda"] for o in v]), np.array(y)


def points(T, G):
    """(R, Lambda) of round drops: large drops in slow flow, small drops held on a node at tau+ = 1"""
    big = [f for f in json.load(open(D / "symmetric_drops.json"))["fits"] if f["set"] == "slow" and f"G{f['G']}" == G]
    small = [f for f in json.load(open(D / "symmetric_map.json"))["fits"] if f"G{f['G']}" == G and 0.05 < f["Lambda"] < 0.4]
    out = []
    for s in (big, small):
        s, z = sorted(s, key=lambda f: f["Lambda"]), []
        for i in range(len(s[0]["R"])):
            R = float(np.mean([f["R"][i] for f in s]))
            if R < 14 and s is not big:
                continue
            x, y = theory(T, G, R)
            L = np.log([f["Lambda"] for f in s])
            t = CubicSpline(x, y)
            dev = np.array([f["a4R"][i] / f["R"][i] for f in s]) - np.array([float(t(q)) for q in L])
            g = np.linspace(x[0], x[-1], 60)
            q = root(g, t(g) + np.interp(g, L, dev))
            if np.log(q) >= L[0]:  # no points outside the simulated range of Lambda
                z.append((R, q))
        out.append(np.array(z))
    return out


def figure():
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    import large_drop_figures  # noqa: F401  (sets the style)

    T = json.load(open(D / "round_lambda.json"))
    fig, a = plt.subplots(figsize=(3.3, 2.3))
    for G, c, m in (("G-5.8", "#b2312c", "D"), ("G-5.5", "#1f5fa8", "o"), ("G-5.0", "#c77c1e", "s")):
        r = np.geomspace(14.05, 139.5, 80)
        a.plot(r, [root(*theory(T, G, q)) for q in r], color=c, lw=1.1)
        big, small = points(T, G)
        a.plot(*big.T, m, color=c, ms=4, mew=0.9)
        a.plot(*small.T, m, color=c, ms=4, mfc="white", mew=0.9)
        z = root(np.log([o["Lambda"] for o in T if o["model"] == G]), np.array([o["B"] for o in T if o["model"] == G]))
        a.plot([140, 175], [z, z], color=c, lw=1.1, ls=":")
        a.text(33, {"G-5.8": 0.269, "G-5.5": 0.207, "G-5.0": 0.151}[G], f"$G={G[1:]}$", color=c, fontsize=8)
        print(G, "limit", round(z, 4), "large", np.round(big, 4).tolist(), "small", np.round(small, 4).tolist(), "theory at 20, 40, 90", [round(root(*theory(T, G, q)), 3) for q in (20, 40, 90)])
    a.set(xscale="log", xlim=(13, 175), ylim=(0.05, 0.29), xlabel=r"$R$", ylabel=r"$\Lambda$ at which $a_4=0$")
    a.set_xticks([15, 20, 30, 40, 60, 90, 140], ["15", "20", "30", "40", "60", "90", "140"])
    a.minorticks_off()
    fig.savefig(ROOT / "manuscript/figs/round_lambda.pdf")


def contour():
    """contour minus equimolar amplitude: theory with the reading at the nodes against the averages of the large drops; bias of the linear fits"""
    S = json.load(open(D / "symmetric_drops.json"))
    small = [f for f in json.load(open(D / "symmetric_map.json"))["fits"] if 0.12 < f["Lambda"] < 0.51]
    fix = lambda x: 1 / 6 if near(x, 1 / 6) else x  # noqa: E731
    big = sorted({(r["G"], r["Lambda"]) for r in S["runs"]})
    jobs = [(f"G{G}", fix(L), float(R)) for G, L in big for R in (20, 30, 40, 60, 90, 140)] + [(f"G{f['G']}", fix(f["Lambda"]), float(R)) for f in small for R in f["R"]]
    with ProcessPoolExecutor(2) as ex:
        res = dict(zip(jobs, ex.map(one, jobs)))
    out = dict(large=[], small=[])
    for G, L in big:
        for R in (20, 30, 40, 60, 90, 140):
            o = res[f"G{G}", fix(L), float(R)]
            v = [r["a4"] - r["a4_eq"] for r in S["runs"] if (r["G"], r["Lambda"], r["Rt"]) == (G, L, R) and r["taup"] >= 2]
            out["large"].append(dict(G=G, Lambda=L, R=R, theory=o["contour"] - o["a4"] + o["nodes"], nodes=o["nodes"], drops=float(np.mean(v)), n=len(v)))
    for f in small:
        o, R = [res[f"G{f['G']}", fix(f["Lambda"]), float(R)] for R in f["R"]], np.array(f["R"])
        out["small"].append(dict(G=f["G"], Lambda=f["Lambda"], R=f["R"], bias=float(np.polyfit(R, R * [q["contour"] - q["a4"] + q["nodes"] for q in o], 1)[0])))
    json.dump(out, open(D / "contour_term.json", "w"), indent=1)


if __name__ == "__main__":
    dict(compute=compute, contour=contour).get("".join(sys.argv[1:]), figure)()
