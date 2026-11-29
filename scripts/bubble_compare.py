"""Bubble vs prediction at each radius (pressure form): outward m_b = m4_b + [-qK D_b - q[K Gamma_code]_dm]/R,
m4_b = -m4_drop, D_b = R p4,l/c_l^2 (measured liquid pressure outside), Gamma_code from curved_bubble_<Lambda>.json
(family with the bubble's liquid velocity). Compared with the measured Stokes-average flux and a4R via the identity."""
import json, sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "data/closure"
NU, SIG, CL2 = 1 / 6, 0.059, 0.16012
g = np.linspace(0, np.pi / 4, 4001)
def ext(th, v):
    t = np.concatenate([-th[::-1], th, np.pi / 2 - th[::-1]]); w = np.concatenate([v[::-1], v, v[::-1]]); o = np.argsort(t)
    return np.interp(g, t[o], w[o])
avg = lambda f: np.trapezoid(f, g) / (np.pi / 4)  # noqa: E731
amp4 = lambda f: 2 * np.trapezoid(f * np.cos(4 * g), g) / (np.pi / 4)  # noqa: E731
def kin(K, f):
    h = K * f; h = h - avg(h) / avg(K) * K; return amp4(h)
lam = float(sys.argv[1]); q = 2 * lam
Bd = json.load(open(D / f"curved_bubble_{lam}.json"))["rows"]; Dd = json.load(open(D / f"curved2_{lam}.json"))["rows"]
th = np.array([x["theta"] for x in Bd]); K = ext(th, np.array([x["K"] for x in Bd]))
Gb = ext(th, np.array([x["Gamma"] for x in Bd])); Gd = ext(np.array([x["theta"] for x in Dd]), np.array([x["Gamma"] for x in Dd]))
m4d = json.load(open(D / f"curved_{lam}.json"))["m4_O1"]
print(f"Gamma_4: drop family {amp4(Gd):+.4f}, bubble family {amp4(Gb):+.4f}; Gamma part of m1: drop {-q * kin(K, Gd):+.4f}, bubble {-q * kin(K, Gb):+.4f}")
qK = q * kin(K, np.cos(4 * g))
for spec in sys.argv[2:]:   # R:Rm_avg:Rp4
    R, Rm, Rp4 = map(float, spec.split(":"))
    pred = -m4d * R - qK * Rp4 / CL2 - q * kin(K, Gb)
    print(f"   R {R:5.2f}: R m measured {Rm:+.4f}  predicted {pred:+.4f}  (m4 {-m4d * R:+.4f}, pressure {-qK * Rp4 / CL2:+.4f}, Gamma {-q * kin(K, Gb):+.4f})")
