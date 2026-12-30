"""Paper figure: lattice-offset (terrace) theory. (a) rho*(s) of static axis interfaces (theory/axis_band.py);
(b) offset deviations of the fourfold flux, drops and bubbles, measured vs first-order theory;
(c) the same for a4 R of the drops (through a4 = -nu m / sigma)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
band = json.load(open(D / "axis_band.json")); Td = json.load(open(D / "terrace_linear.json"))
Tb = json.load(open(D / "terrace_linear_bubbles.json")); C = json.load(open(D / "centres.json"))
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4))
rows = [r for r in band["rows"] if r["res"] < 1e-8]; s = np.array([r["s"] for r in rows]); rl = np.array([r["rho_l"] for r in rows])
o = np.argsort(s); ax[0].plot(s[o], 1e3 * (rl[o] - band["mean_l"]), "o", ms=2.5, color="C0")
ss = np.linspace(0, 1, 200); g1 = complex(*band["g"][1])
ax[0].plot(ss, 1e3 * 2 * (g1 * np.exp(2j * np.pi * ss)).real, "-", lw=0.8, color="k")
ax[0].set_xlabel(r"offset $\zeta$"); ax[0].set_ylabel(r"$10^3[\rho^\ast(\zeta)-\langle\rho^\ast\rangle]$")
cols = {0.125: "C0", 0.1667: "C1", 0.25: "C2", 0.35: "C3"}
for t in Td:
    m, p = np.array(t["m"]), np.array(t["pred"])
    ax[1].plot(1e4 * (p - p.mean()), 1e4 * (m - m.mean()), "o", ms=2.5, color=cols[t["Lambda"]])
for t in Tb:
    m, p = np.array(t["m_out"]), np.array(t["pred"])
    ax[1].plot(1e4 * (p - p.mean()), 1e4 * (m - m.mean()), "^", ms=2.5, mfc="none", color=cols[t["Lambda"]])
nu, sig = 1 / 6, 0.0636  # virial tension
for t in Td:
    cs = sorted([c for c in C if c["Lambda"] == t["Lambda"] and c["Rt"] == t["Rt"]], key=lambda c: c["k"])
    a = np.array([c["a4R"] for c in cs]); p = -(nu / sig) * np.array(t["R"]) * np.array(t["pred"])
    ax[2].plot(100 * (p - p.mean()), 100 * (a - a.mean()), "o", ms=2.5, color=cols[t["Lambda"]], label=f"$\\Lambda={t['Lambda']:g}$" if t["Rt"] == 20 else None)
for a_, lim in ((ax[1], 2), (ax[2], 1.6)):
    a_.plot([-lim, lim], [-lim, lim], "k:", lw=0.8)
ax[1].set_xlabel(r"$10^4\,\delta m$ (theory)"); ax[1].set_ylabel(r"$10^4\,\delta m$ (measured)")
ax[2].set_xlabel(r"$10^2\,\delta(a_4R)$ (theory)"); ax[2].set_ylabel(r"$10^2\,\delta(a_4R)$ (measured)")
ax[2].legend(fontsize=6, frameon=False, loc="lower right")
for i, a_ in enumerate(ax):
    a_.text(0.03, 0.9, f"({'abc'[i]})", transform=a_.transAxes)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "manuscript/figs/offsets.pdf"; fig.savefig(out); print("wrote", out)
