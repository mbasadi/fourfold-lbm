"""Second-order (O(kappa^2)) inner problem of a drop at one orientation theta0.

O(1):      flat members P0(theta) at theta0 + k h (k = -2..2), zero-shear family with the closure flux J0(theta) and the
           order-one liquid velocity V0 sin 4theta (theory/o1_outer.py), aligned on the equimolar surface.
O(kappa):  L P1 = -C1[P0] at theta0 and theta0 +- h, each with its own lattice operators, with the drop's first-order
           state imposed: through-flux J1(theta) (kinetic relation with the drop's liquid drive), liquid tangential
           velocity V1 sin 4theta, liquid shear of the order-one outer flow.
O(kappa^2): L P2 = -( C2[P0] + C1'[P0] P1 + 1/2 N''[P1, P1] ), windowed, with zero second-order through-flux:
           the liquid-density shift Gamma2 at which the curved interface carries no flux at this order, and the
           second-order side fluxes. C2 is checked against bent lattice fields (theory/curved2nd.py).
Usage: inner2.py LAMBDA THETA_DEG [V1]  -> prints and appends to data/closure/inner2_<Lambda>.jsonl"""
import json
import sys
from pathlib import Path

import numpy as np

import curved
import curved2nd
from flat1d import psi

ROOT = Path(__file__).resolve().parents[1]
import os
EXT2 = tuple(float(x) for x in os.environ.get("EXT2", "2,6,20").split(","))
EXT2 = (int(EXT2[0]), EXT2[1], EXT2[2])
NU, CL2, RHO_L = 1 / 6, 0.16012, 2.2477


class Node(curved.Curved):
    """First-order problem at one angle, on a given aligned family (fs, members at theta -h, 0, +h)."""

    def __init__(self, theta, lam, q, fs, mems, z0, h, **kw):
        super().__init__(theta, lam, q=q, **kw)
        self.fs, self.z0, self.dth = fs, z0, h
        self.r0, self.J0 = mems[0]["r"], mems[0]["J"]
        self.F0 = fs.force(self.r0)
        self.dr = (mems[1]["r"] - mems[-1]["r"]) / (2 * h)
        self.dJ = (mems[1]["J"] - mems[-1]["J"]) / (2 * h)
        self.dF = (mems[1]["F"] - mems[-1]["F"]) / (2 * h)
        self.family_err = 0.0


def set_extrap(nd, deg=1, d0=10.0, d1=18.0):
    """Bulk extrapolation to the equimolar surface with a polynomial of degree deg fitted over d0..d1 on each side.
    First-order bulk fields are linear in phi (outer Taylor expansion); second-order ones are quadratic."""
    nd.ext_d0, nd.ext_d1 = d0, d1

    def weights(side, d0=None, d1=None, which=0):
        d0 = nd.ext_d0 if d0 is None else d0; d1 = nd.ext_d1 if d1 is None else d1
        dz = ((nd.fs.z - nd.z0) + nd.L / 2) % nd.L - nd.L / 2
        sel = (side * dz > d0) & (side * dz < d1)
        x = dz[sel]
        if side > 0 and os.environ.get("OSEEN") == "1":
            # vapour: advection-diffusion by the order-one normal velocity u_n = q J0n / rho_v gives exp(u_n phi / nu);
            # basis 1, phi, phi^2, E, phi E with E = exp(u_n phi / nu); value / slope at phi = 0 of the fitted model
            rv = float(np.median(nd.r0[(dz > 20) & (dz < 40)]))
            Jn0 = float(np.median((nd.fs.nh @ nd.J0)[(dz > 20) & (dz < 40)]))
            a = nd.q * Jn0 / rv / NU
            E = np.exp(a * x)
            X = np.c_[np.ones_like(x), x, x**2, E, x * E]
            v0 = np.array([1.0, 0.0, 0.0, 1.0, 0.0]) if which == 0 else np.array([0.0, 1.0, 0.0, a, 1.0])
            w = np.zeros(len(dz)); w[sel] = v0 @ np.linalg.pinv(X)
            return w
        X = np.vander(x, deg + 1, increasing=True)
        w = np.zeros(len(dz)); w[sel] = np.linalg.pinv(X)[which]
        return w

    def extrap(f, side, d0=None, d1=None):
        w0, w1 = weights(side, d0, d1, 0), weights(side, d0, d1, 1)
        return w0 @ f, w1 @ f
    nd.extrap_weights, nd.extrap = weights, extrap


def solve_bordered(nd, C, flux_target=0.0, ut_l_target=None, shear_slope_l=None, shear_slope_v=None, pin="equimolar", flux_w=None):
    """curved.Curved.solve with a given (windowed) source C and a prescribed mean through-flux."""
    fs = nd.fs
    n = fs.n
    Jm = nd.Jm if hasattr(nd, "Jm") else nd.jacobian()
    bl, bv = nd.bump(nd.L / 2), nd.bump(0.0)
    nh, th = fs.nh, fs.th
    cols = []
    for vec, shape, row in ((nh, fs.phi / nd.h, "mom"), (nh, bv, "mom"), (th, bl, "mom"), (th, bv, "mom"),
                            (None, bv, "mas"), (None, bl, "mas")):
        col = np.zeros(3 * n)
        if row == "mom":
            col[n:2 * n] = vec[0] * shape
            col[2 * n:] = vec[1] * shape
        else:
            col[:n] = shape
        cols.append(col)
    M = np.hstack([Jm, np.array(cols).T])
    rows, rhs = [], []
    c = np.zeros(M.shape[1]); c[:n] = 1; rows.append(c); rhs.append(0.0)
    if ut_l_target is None:
        for comp in range(2):
            c = np.zeros(M.shape[1]); c[n + comp * n:2 * n + comp * n] = 1; rows.append(c); rhs.append(0.0)
    else:
        c = np.zeros(M.shape[1])
        for comp in range(2):
            c[n + comp * n:2 * n + comp * n] = nh[comp]
        rows.append(c); rhs.append(0.0)
        c = np.zeros(M.shape[1]); w0 = nd.extrap_weights(-1, which=0); rl_ = nd.plateau_l(fs, nd.r0)
        for comp in range(2):
            c[n + comp * n:2 * n + comp * n] = th[comp] * w0 * nd.q / rl_
        rows.append(c); rhs.append(ut_l_target)
    if pin == "equimolar":
        # equimolar surface of interface 1 kept at z0: half-slab excess mass relative to the linearly extrapolated bulks
        i0 = int(nd.L / 2 / nd.h); zs, ze = fs.z[i0], fs.z[-1] + nd.h
        ll, lv = nd.z0 - zs, ze - nd.z0
        c = np.zeros(M.shape[1]); c[i0:n] = nd.h
        c[:n] -= ll * nd.extrap_weights(-1, which=0) - ll**2 / 2 * nd.extrap_weights(-1, which=1)
        c[:n] -= lv * nd.extrap_weights(+1, which=0) + lv**2 / 2 * nd.extrap_weights(+1, which=1)
    else:
        # local pin: no component along the translation mode d rho0/dz within 6 lu of the interface
        zz = ((fs.z - nd.z0) + nd.L / 2) % nd.L - nd.L / 2
        drho = np.fft.ifft(1j * fs.kk * np.fft.fft(nd.r0)).real
        c = np.zeros(M.shape[1]); c[:n] = drho * np.exp(-0.5 * (zz / 3.0) ** 2)
    rows.append(c); rhs.append(0.0)
    c = np.zeros(M.shape[1])
    if flux_w is None:
        wl, wv = nd.extrap_weights(-1), nd.extrap_weights(+1)
        wsum = 0.5 * (wl + wv)
    else:
        wsum = flux_w
    for comp in range(2):
        c[n + comp * n:2 * n + comp * n] = nh[comp] * wsum
    rows.append(c); rhs.append(flux_target)
    if shear_slope_l is not None:
        c = np.zeros(M.shape[1]); ws = nd.extrap_weights(-1, which=1); rl = nd.plateau_l(fs, nd.r0)
        for comp in range(2):
            c[n + comp * n:2 * n + comp * n] = th[comp] * ws * nd.q / rl
        rows.append(c); rhs.append(shear_slope_l)
    if shear_slope_v is not None:
        c = np.zeros(M.shape[1]); ws = nd.extrap_weights(+1, which=1)
        zz = ((fs.z - nd.z0) + nd.L / 2) % nd.L - nd.L / 2
        rv_ = nd.r0[np.argmin(np.abs(zz - 14))]
        for comp in range(2):
            c[n + comp * n:2 * n + comp * n] = th[comp] * ws * nd.q / rv_
        rows.append(c); rhs.append(shear_slope_v)
    Mfull = np.vstack([M, np.array(rows)])
    b = np.concatenate([-C, rhs])
    sol, *_ = np.linalg.lstsq(Mfull, b, rcond=None)
    nd.r1, nd.J1, nd.amps = sol[:n], sol[n:3 * n].reshape(2, n), sol[3 * n:]
    nd.lin_resid = np.abs(Mfull @ sol - b).max()
    return nd.measure()


def run(lam, th0, V0, J0fun, J1fun, V1, S4, Vv0, Sv, h=2e-3, verbose=True, win=22.0, L=128.0, taper=4.0):
    q = 2 * lam
    base = curved2nd.Curved2(th0, lam, q=q, dth=h, win=win, L=L, taper=taper)
    # FAM3=1: members from cflat.CFanSlab3 (both bulks next to interface 1 shear-free); the CFanSlab2 members carry a
    # liquid shear j_n * slip / mu whose theta-derivative is a phi-linear first-order mass source (1.3e-4 per lu at 17 deg)
    base.fam3 = os.environ.get("FAM3") == "1"
    Ufun = lambda t: V0 * np.sin(4 * t)  # noqa: E731
    # ---- O(1) members at theta0 + k h, aligned on theta0's equimolar surface, same liquid plateau ----
    fs0, r0, J0, e0 = base.member2(th0, Jn0=J0fun(th0), Ul=Ufun(th0))
    rl0 = base.plateau_l(fs0, r0); z0 = base.ze1(fs0, r0)
    mem, fss = {0: dict(r=r0, J=J0, F=fs0.force(r0))}, {0: fs0}
    for k in (-2, -1, 1, 2):
        th = th0 + k * h
        fs, r, J, e = base.member2(th, rho_target=rl0, Ul=Ufun(th))
        d = z0 - base.ze1(fs, r); m = np.exp(1j * fs.kk * (-d))
        sh = lambda f: np.fft.ifft(np.fft.fft(f) * m).real  # noqa: E731
        F = fs.force(r)
        mem[k] = dict(r=sh(r), J=np.array([sh(J[0]), sh(J[1])]), F=np.array([sh(F[0]), sh(F[1])]))
        fss[k] = fs
    if verbose:
        print(f"theta {np.degrees(th0):.2f}: members done", flush=True)
    # ---- O(kappa) at theta0 - h, theta0, theta0 + h ----
    P1 = {}
    for kc in (-1, 0, 1):
        thc = th0 + kc * h
        nd = Node(thc, lam, q, fss[kc], {j: mem[kc + j] for j in (-1, 0, 1)}, z0, h, win=win, L=L, taper=taper)
        C = nd.source()
        rl = nd.plateau_l(nd.fs, nd.r0)
        zz = ((nd.fs.z - z0) + nd.L / 2) % nd.L - nd.L / 2; rv0 = nd.r0[np.argmin(np.abs(zz - 14))]
        o = solve_bordered(nd, C, flux_target=J1fun(thc), ut_l_target=V1 * np.sin(4 * thc),
                           shear_slope_l=S4 * np.sin(4 * thc) / (rl * NU) + V0 * np.sin(4 * thc),
                           shear_slope_v=Sv * np.sin(4 * thc) / (rv0 * NU) + Vv0 * np.sin(4 * thc))
        P1[kc] = dict(r=nd.r1, J=nd.J1, out=o, nd=nd)
    o1 = P1[0]["out"]
    if verbose:
        print(f"   first order: d_rho_l {o1['d_rho_l']:+.4f} dJn_l {o1['dJn_l']:+.4f} dJn_v {o1['dJn_v']:+.4f} resid {P1[0]['nd'].lin_resid:.1e}", flush=True)
    # ---- O(kappa^2) source at theta0 ----
    c2 = curved2nd.Curved2(th0, lam, q=q, dth=h, win=win, L=L, taper=taper)
    c2.fs, c2.z0, c2.r0, c2.J0, c2.F0 = fs0, z0, r0, J0, mem[0]["F"]
    c2.mem = {k: mem[k] for k in (-1, 0, 1)}
    _, C2, parts = c2.source_orders()

    def C1_of(eps):
        """First-order source at theta0 (op1 + F1 stencil part) for the family P0 + eps P1 (members' own stencils)."""
        fam = {}
        for k in (-1, 0, 1):
            r = mem[k]["r"] + eps * P1[k]["r"]; J = mem[k]["J"] + eps * P1[k]["J"]
            fam[k] = (r, J, fss[k].force(r))
        cc = curved2nd.Curved2(th0, lam, q=q, dth=h, win=win, L=L, taper=taper)
        cc.fs, cc.z0 = fs0, z0
        rs = {k: fam[k][0] for k in (-1, 0, 1)}
        F1 = cc.force_corr(rs, 1)
        r_, J_, F_ = fam[0]
        return cc.op(fam, 1) + cc.core_lin_F(r_, J_, F_, F1)

    eps = 1e-3
    dC1 = (C1_of(eps) - C1_of(-eps)) / (2 * eps)
    nd0 = P1[0]["nd"]
    x0 = (r0, J0)
    cp = nd0.core(r0 + eps * P1[0]["r"], J0 + eps * P1[0]["J"])
    cm = nd0.core(r0 - eps * P1[0]["r"], J0 - eps * P1[0]["J"])
    c0 = nd0.core(r0, J0)
    NL = (cp + cm - 2 * c0) / (2 * eps**2)
    w = nd0.window(); W3 = np.concatenate([w, w, w])
    S2 = (C2 + dC1 + NL) * W3
    if os.environ.get("KCUT"):
        # remove lattice-commensurate components (k n ~ 2 pi (p, q)), which are near-null modes of the continuous
        # flat equations at orientations close to a rational one (bulk_modes.py) and alias to high grid wavenumbers
        kc = float(os.environ["KCUT"]); msk = (np.abs(fs0.kk) < kc).astype(float)
        nn = fs0.n
        S2 = np.concatenate([np.fft.ifft(np.fft.fft(S2[i * nn:(i + 1) * nn]) * msk).real for i in range(3)])
        C2, dC1, NL = [np.concatenate([np.fft.ifft(np.fft.fft((X * W3)[i * nn:(i + 1) * nn]) * msk).real for i in range(3)]) / np.where(W3 > 0, W3, 1) for X in (C2, dC1, NL)]
    set_extrap(nd0, deg=EXT2[0], d0=EXT2[1], d1=EXT2[2])
    PIN2 = os.environ.get("PIN2", "local")
    # second-order tangential conditions from the outer flow: slopes of u_t2 (per kappa^2) on each side,
    # = 1/R coefficients of R du_t/dr of the outer flow (env TANG2="b_l,b_v", sin 4theta amplitudes)
    kw2 = {}
    if os.environ.get("TANG2"):
        bl, bv = (float(v) for v in os.environ["TANG2"].split(","))
        kw2 = dict(shear_slope_l=bl * np.sin(4 * th0), shear_slope_v=bv * np.sin(4 * th0))
    # UT2: second-order liquid tangential velocity at the interface (sin 4theta amplitude, per kappa^2). Without it the
    # uniform tangential translation of P2 is left to the least-squares solve (tens per kappa^2), and the lattice's
    # non-Galilean coupling d rho/dU ~ -3e-3 (flat state, 17 deg) feeds it into Gamma2.
    if os.environ.get("UT2") is not None:
        kw2["ut_l_target"] = float(os.environ["UT2"]) * np.sin(4 * th0)
    fw, ftarget = None, 0.0
    # FLUXW = "sa,sb,ds,ja,jb": source fit range/degree and flux averaging range (lu) of the matched flux
    FW = [float(x) for x in os.environ.get("FLUXW", "8,30,2,10,26").split(",")]
    if os.environ.get("FLUXC"):
        # matched flux: in the bulk dJn/dphi = -2 S_mass (checked); continue S_mass polynomially (quadratic fit 8-30 lu)
        # to the interface on each side, J_c = Jn + 2 int_0^phi S_fit; zero matched flux <=> mean_w Jn = -2 mean_w P
        zz = ((fs0.z - z0) + nd0.L / 2) % nd0.L - nd0.L / 2
        Sm = S2[:fs0.n]
        fw = np.zeros(fs0.n); Pbar = 0.0
        for side in (-1, 1):
            sel_f = (side * zz > FW[0]) & (side * zz < FW[1])
            cpoly = np.polyfit(zz[sel_f], Sm[sel_f], int(FW[2]))
            P = np.polyval(np.polyint(cpoly), zz)
            sel = (side * zz > FW[3]) & (side * zz < FW[4])
            fw[sel] += 0.5 / sel.sum()
            Pbar += 0.5 * P[sel].mean()
        ftarget = -2 * Pbar
    o2 = solve_bordered(nd0, S2, flux_target=ftarget, pin=PIN2, flux_w=fw, **kw2)
    if fw is not None:
        Jn2 = nd0.fs.nh @ nd0.J1
        res_extra = {}
        for side, nm in ((-1, "l"), (1, "v")):
            sel_f = (side * zz > FW[0]) & (side * zz < FW[1]); cpoly = np.polyfit(zz[sel_f], Sm[sel_f], int(FW[2]))
            P = np.polyval(np.polyint(cpoly), zz); sel = (side * zz > FW[3]) & (side * zz < FW[4])
            Jc = Jn2 + 2 * P
            res_extra[f"Jc_{nm}"] = float(Jc[sel].mean()); res_extra[f"Jc_{nm}_spread"] = float(np.ptp(Jc[sel]))
    if os.environ.get("SAVE"):
        np.savez(os.environ["SAVE"], z=nd0.fs.z - z0, r2=nd0.r1, J2=nd0.J1, nh=nd0.fs.nh, th=nd0.fs.th, S2=S2,
                 r1=P1[0]["r"], J1=P1[0]["J"], r0=r0, J0=J0)
    res = dict(theta=th0, V0=V0, V1=V1, J0=J0fun(th0), J1=J1fun(th0), Gamma1=o1["d_rho_l"], dJ1_l=o1["dJn_l"], dJ1_v=o1["dJn_v"],
               ut1_l=o1.get("ut1_l0"), ut1_v=o1.get("ut1_v0"),
               Gamma2=o2["d_rho_l"], dJ2_l=o2["dJn_l"], dJ2_v=o2["dJn_v"], dp_v2=o2["dp_v"], laplace2=o2["laplace"],
               resid2=nd0.lin_resid, parts=dict(C2=float(np.abs(C2 * W3).max()), dC1=float(np.abs(dC1 * W3).max()), NL=float(np.abs(NL * W3).max())))
    # split of Gamma2 by source piece (linear problem)
    for name, S in (("C2", C2 * W3), ("dC1", dC1 * W3), ("NL", NL * W3)):
        if fw is not None:
            Smp = S[:fs0.n]; Pb = 0.0
            for side in (-1, 1):
                sel_f = (side * zz > FW[0]) & (side * zz < FW[1]); cp_ = np.polyfit(zz[sel_f], Smp[sel_f], int(FW[2]))
                Pp = np.polyval(np.polyint(cp_), zz); sel = (side * zz > FW[3]) & (side * zz < FW[4]); Pb += 0.5 * Pp[sel].mean()
            kwp = {"ut_l_target": 0.0} if "ut_l_target" in kw2 else {}
            res[f"Gamma2_{name}"] = solve_bordered(nd0, S, flux_target=-2 * Pb, pin=PIN2, flux_w=fw, **kwp)["d_rho_l"]
        else:
            res[f"Gamma2_{name}"] = solve_bordered(nd0, S, flux_target=0.0, pin=PIN2)["d_rho_l"]
    res["tang2"] = os.environ.get("TANG2", "")
    res["fam3"] = os.environ.get("FAM3") == "1"; res["oseen"] = os.environ.get("OSEEN") == "1"
    res["fluxw"] = os.environ.get("FLUXW", ""); res["ext2_env"] = os.environ.get("EXT2", ""); res["L"] = kw.get("L") if "kw" in dir() else None
    res["ut2"] = os.environ.get("UT2")
    res["ut2_l_out"] = o2.get("ut1_l0"); res["ut2_v_out"] = o2.get("ut1_v0")
    if fw is not None:
        res.update(res_extra); res["fluxc"] = True; res["kcut"] = os.environ.get("KCUT", "")
    if verbose:
        print(f"   second order: Gamma2 {res['Gamma2']:+.4f} (C2 {res['Gamma2_C2']:+.4f}, C1'P1 {res['Gamma2_dC1']:+.4f}, N''P1P1 {res['Gamma2_NL']:+.4f})"
              f" dJ2_l {res['dJ2_l']:+.4f} dJ2_v {res['dJ2_v']:+.4f} resid {res['resid2']:.1e}", flush=True)
    return res


def drop_inputs(lam, V0=None):
    """Order-one and first-order drop data at Lambda from the inner-problem files: closure flux J0(theta), first-order
    flux J1(theta) = K (rho_l1 + D0 cos4theta - Gamma(theta; V0)), D0 = -10 nu (rho_l V0 + m4)/c_l^2."""
    D = ROOT / "data/closure"
    cur = json.load(open(D / f"curved_{lam}.json"))
    o1 = {round(x["Lambda"], 4): x for x in json.load(open(D / "o1_outer.json"))}[round(lam, 4)]
    V0 = o1["pred"]["V_l"] if V0 is None else V0
    S4 = o1["pred"]["RS_l"]; Vv0, Sv = o1["pred"]["V_v"], o1["pred"]["RS_v"]
    m4 = cur["m4_O1"]
    th = np.array([x["theta"] for x in cur["rows"]]); K = np.array([x["K"] for x in cur["rows"]]); J0 = np.array([x["Jhat"] for x in cur["rows"]])
    c2 = json.load(open(D / f"curved2_{lam}.json"))["rows"]; Uused = {round(x["Lambda"], 4): x for x in json.load(open(D / "outer_tangential.json"))}[round(lam, 4)]["ut_l_inf"]
    th2 = np.array([x["theta"] for x in c2]); G1 = np.array([x["Gamma"] for x in c2])
    f0 = D / f"curved2U_{lam}_0.0.json"
    if f0.exists():
        z = json.load(open(f0))["rows"]; thz = np.array([x["theta"] for x in z]); Gz = np.interp(th2, thz, [x["Gamma"] for x in z])
        Gam = Gz + (G1 - Gz) * V0 / Uused
    else:
        Gam = G1
    D0 = -10 * NU * (RHO_L * V0 + m4) / CL2
    Kc = np.interp(th2, th, K)
    g = np.linspace(0, np.pi / 4, 2001)
    Ki, Gi = np.interp(g, th2, Kc), np.interp(g, th2, Gam)
    rl1 = -np.trapezoid(Ki * (D0 * np.cos(4 * g) - Gi), g) / np.trapezoid(Ki, g)
    J0fun = lambda t: float(np.interp(t, th, J0))  # noqa: E731
    J1fun = lambda t: float(np.interp(t, th2, Kc * (rl1 + D0 * np.cos(4 * th2) - Gam)))  # noqa: E731
    return V0, S4, J0fun, J1fun, dict(rho_l1=rl1, D0=D0, m4=m4, Vv0=Vv0, Sv=Sv)


def fold(t):
    """orientation -> [0, pi/4] by the square symmetry (theta -> theta + pi/2, theta -> -theta)"""
    t = np.mod(t, np.pi / 2)
    return np.pi / 2 - t if t > np.pi / 4 else t


def o1_full(m4, s4, T4, inner_rho, outer_rho, R=1.0):
    """Order-one Stokes mode-4 flow (as theory/bubble_predict.o1) with interior phase inner_rho and exterior outer_rho:
    interface values of u_theta, R S_rt and pressure on both sides."""
    from interface_stress import BASIS
    mui, mue = inner_rho * NU, outer_rho * NU; Ip, Ep = (4, 6), (-4, -2)
    row = lambda w, pw, mu: [BASIS[k][w](R, mu) for k in pw]  # noqa: E731
    M = np.zeros((4, 4)); b = np.zeros(4)
    M[0, :2] = row(0, Ip, mui); b[0] = m4 / inner_rho
    M[1, 2:] = row(0, Ep, mue); b[1] = m4 / outer_rho
    vi, ve = row(1, Ip, mui), row(1, Ep, mue)
    if inner_rho < outer_rho:
        M[2, :2] = vi; M[2, 2:] = [-x for x in ve]
    else:
        M[2, :2] = [-x for x in vi]; M[2, 2:] = ve
    b[2] = s4
    M[3, :2] = [-x for x in row(4, Ip, mui)]; M[3, 2:] = row(4, Ep, mue); b[3] = 4 * T4
    c = np.linalg.solve(M, b)
    f = lambda w, cs, pw, mu: sum(ci * BASIS[k][w](R, mu) for ci, k in zip(cs, pw))  # noqa: E731
    return dict(V_i=f(1, c[:2], Ip, mui), V_e=f(1, c[2:], Ep, mue), RS_i=f(4, c[:2], Ip, mui), RS_e=f(4, c[2:], Ep, mue),
                p_i=f(2, c[:2], Ip, mui), p_e=f(2, c[2:], Ep, mue))


RHO_V = 0.0566


def bubble_inputs(lam):
    """Code-frame inputs for a bubble (liquid outside). The code solves a drop-like problem at orientation theta + pi
    (liquid -> vapour normal pointing to the bubble's centre) with curvature kappa_code = -1/R, so
      O(1):  U_code = -V_b (liquid velocity along the code tangent), closure flux J0 unchanged (m_b = -m4);
      O(1/R): flux J1_code = outward 1/R flux m1 = K (rho_l1c + D_c cos4theta - Gamma_b,code), D_c = -D_b with
              D_b = R p4,l / c_l^2 of the exterior Stokes flow; liquid velocity V1_code = +V1_b;
              shear slopes (per kappa_code, d u_code/d phi) = -R du_theta/dr = -(R S_rt/mu + u_theta) on each side;
      O(1/R^2): physical density shift +Gamma2_code, outward flux -J2_code, so b_bubble = -(drop formula in code
              quantities) once the measured drive is removed.
    Gamma_b,code(theta; U) from curved_bubble_<Lambda>.json, moved to the order-one U_code with the liquid viscous
    normal stress, dGamma/dU = -8 rho_l nu cos4theta / c_l^2 (checked against curved_bubbleVa: 1 %)."""
    D = ROOT / "data/closure"
    cur = json.load(open(D / f"curved_{lam}.json"))
    o = {round(x["Lambda"], 4): x for x in json.load(open(D / "o1_outer.json"))}[round(lam, 4)]
    m4 = cur["m4_O1"]
    b = o1_full(-m4, -o["s4"], o["T4"], RHO_V, RHO_L)
    Vb, Vvb = b["V_e"], b["V_i"]
    Uc = -Vb
    th = np.array([x["theta"] for x in cur["rows"]]); K = np.array([x["K"] for x in cur["rows"]]); J0 = np.array([x["Jhat"] for x in cur["rows"]])
    cb = json.load(open(D / f"curved_bubble_{lam}.json"))
    thb = np.array([x["theta"] for x in cb["rows"]])
    Gb = np.array([x["Gamma"] for x in cb["rows"]]) - 8 * RHO_L * NU / CL2 * np.cos(4 * thb) * (Uc - (-cb["V_b"]))
    Db = b["p_e"] / CL2; Dc = -Db
    Kc = np.interp(thb, th, K)
    g = np.linspace(0, np.pi / 4, 2001)
    Ki, Gi = np.interp(g, thb, Kc), np.interp(g, thb, Gb)
    rl1 = -np.trapezoid(Ki * (Dc * np.cos(4 * g) - Gi), g) / np.trapezoid(Ki, g)
    J0fun = lambda t: float(np.interp(fold(t), th, J0))  # noqa: E731
    J1fun = lambda t: float(np.interp(fold(t), thb, Kc * (rl1 + Dc * np.cos(4 * thb) - Gb)))  # noqa: E731
    S4c = -b["RS_e"]; Svc = -b["RS_i"]; Vv0c = -Vvb
    return Uc, S4c, J0fun, J1fun, dict(rho_l1=rl1, D0=Dc, D_b=Db, m4=m4, Vv0=Vv0c, Sv=Svc, V_b=Vb, V_vb=Vvb)


if __name__ == "__main__":
    lam, deg = float(sys.argv[1]), float(sys.argv[2])
    V1 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    import os
    kw = dict(h=float(os.environ.get("DTH", 2e-3)), win=float(os.environ.get("WIN", 22.0)), L=float(os.environ.get("LSLAB", 128.0)), taper=float(os.environ.get("TAPER", 4.0)))
    KIND = os.environ.get("KIND", "drop")
    if KIND == "bubble":
        V0, S4, J0f, J1f, info = bubble_inputs(lam)
        print(f"bubble (code frame): U {V0:+.5f} S4 {S4:+.5f} Sv {info['Sv']:+.5f} Vv0 {info['Vv0']:+.5f} D_c {info['D0']:+.4f}", flush=True)
    else:
        V0, S4, J0f, J1f, info = drop_inputs(lam)
    print(f"Lambda {lam}: V0 {V0:+.5f} S4 {S4:+.5f} rho_l1 {info['rho_l1']:+.4f} D0 {info['D0']:+.4f}", flush=True)
    # decomposition of the first-order drive (linear in P1 for the C1'P1 part): VARIANT = comma list of
    # J1 (first-order through-flux off), SL (liquid shear of the O(1) flow off), SV (vapour shear off)
    var = [v for v in os.environ.get("VARIANT", "").split(",") if v]
    Vv0, Sv = info["Vv0"], info["Sv"]
    # MSHEAR=1: the shear slope of each phase is R du_theta/dr = R S_rt/mu + u_theta + 4 u_r (S_rt contains
    # (1/r) d u_r/dtheta, u_r = m/rho); mu * 4 u_r = 4 nu m, the same on both sides (drop m4, bubble -m4)
    mshear = os.environ.get("MSHEAR") == "1"
    if mshear:
        mflux = info["m4"] if KIND != "bubble" else -info["m4"]
        sgn = 1.0 if KIND != "bubble" else -1.0      # code slope = -R du/dr for bubbles
        S4 = S4 + sgn * 4 * NU * mflux; Sv = Sv + sgn * 4 * NU * mflux
    # variants after MSHEAR, so that the switched-off slope is exactly zero
    if "J1" in var: J1f = lambda t: 0.0  # noqa: E731
    if "SL" in var: S4 = -V0 * RHO_L * NU  # liquid slope S4/(rho nu) + V0 = 0
    if "SV" in var: Vv0, Sv = 0.0, 0.0
    th_run = np.radians(deg) + (np.pi if KIND == "bubble" else 0.0)
    r = run(lam, th_run, V0, J0f, J1f, V1, S4, Vv0, Sv, **kw)
    r.update(Lambda=lam, kind=KIND, theta_phys=np.radians(deg), ext2=list(EXT2), variant=",".join(var), mshear=mshear, **kw)
    with open(os.environ.get("OUTJSONL") or (ROOT / f"data/closure/inner2_{lam}.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")
