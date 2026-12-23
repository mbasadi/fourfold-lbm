"""Smoothness of the second-order source C2[P0] in theta: the O(1) family (closure flux, V0 sin4theta, common plateau)
and C2 per angle; prints norms near the interface. Usage: c2scan.py LAMBDA deg1 deg2 ... [L]"""
import sys, os, json
import numpy as np
import curved2nd, inner2
lam = float(sys.argv[1]); degs = [float(x) for x in sys.argv[2:]]
L = float(os.environ.get("LSLAB", 128)); h = float(os.environ.get("DTH", 2e-3))
V0, S4, J0f, J1f, info = inner2.drop_inputs(lam)
for deg in degs:
    th0 = np.radians(deg)
    c = curved2nd.Curved2(th0, lam, q=2 * lam, dth=h, L=L).family_full(Jn0=J0f(th0), Ufun=lambda t: V0 * np.sin(4 * t))
    C1, C2, parts = c.source_orders()
    n = c.fs.n; z = ((c.fs.z - c.z0) + L / 2) % L - L / 2; sel = np.abs(z) < 8
    out = dict(deg=deg, L=L, h=h, C2_mass=float(np.abs(C2[:n][sel]).max()), C2_mom=float(np.abs(C2[n:][np.r_[sel, sel]]).max()),
               C1_mass=float(np.abs(C1[:n][sel]).max()), d2r=float(np.abs((c.mem[1]["r"] - 2 * c.mem[0]["r"] + c.mem[-1]["r"]) / h**2)[sel].max()),
               d2J=float(np.abs((c.mem[1]["J"] - 2 * c.mem[0]["J"] + c.mem[-1]["J"]) / h**2)[:, sel].max()))
    print(json.dumps(out), flush=True)
