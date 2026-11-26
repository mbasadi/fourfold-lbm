"""Position of the surface of tension of steady flat interfaces, from the exact lattice stress.

Exact stress of the lattice scheme: every post-collision population f*_i(x) carries momentum e_i along the
link x -> x + e_i, and every Shan-Chen bond carries (G/2) W_k psi(x) psi(x + e_k) e_k e_k along x -> x + e_k.
Spread uniformly along the links, these give a symmetric pressure tensor P with div P = 0 exactly in a
steady state (the kinetic part has divergence F, the bond part -F). For a flat steady state the normal
component P_nn is then exactly constant, which we check.

Populations of a steady flat state follow from its fields (rho, J, F) by the pair relations of
Appendix A of the manuscript, solved in Fourier space:
    (c - 1 + w+) p + s m = w+ (w_i rho + E_i) + (1 - w+/2) S_i^+
    s p + (c - 1 + w-) m = 3 w_i [w- e_i.j + (1 - w-/2) e_i.F]
(c = cosh D_i, s = sinh D_i; f_i = p + m pre-collision), then f*_i(x) = f_i(x + e_i).

For one interface (liquid on the low-z side) we compute sigma_v = int (P_nn - P_tt) dz and the first moment
M = int (z - z_e)(P_nn - P_tt) dz about the equimolar surface z_e; z_s - z_e = M / sigma_v is the position of
the surface of tension (outward positive). The exact layer balance of a drop (notes, part 7) gives
    a4 = -nu (m_l + m_v)/(2 sigma) - M_4 / (sigma R),
so the layer part of the displacement is A_res = -M_4 / sigma.
Usage: layer_moment.py LAMBDA [LAMBDA ...]     (TRT tau+ = 1, q = 2 Lambda, order-u^2 term included)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
import closure_predict as cp  # noqa: E402
from closure2 import ORIENT_FULL  # noqa: E402
from flat1d import E, W, Flat, force_stencil  # noqa: E402


def populations(fl, r, J, taup=1.0):
    """Pre- and post-collision populations f_i(n), f*_i(n) of a steady flat state (D2Q9)."""
    q = fl.q
    wp, wm = 1 / taup, 1 / (q + 0.5)
    j = q * J
    u = j / r
    F = fl.force(r)
    n = fl.n
    k = 2 * np.pi * np.fft.fftfreq(n)
    f = np.zeros((9, n))
    for i in range(9):
        e, w = E[i], W[i]
        eu, eF = e @ u, e @ F
        Ei = w * r * (4.5 * eu**2 - 1.5 * (u**2).sum(0))
        Sp = w * (9 * eu * eF - 3 * (u * F).sum(0))
        rhs1 = wp * (w * r + Ei) + (1 - wp / 2) * Sp
        rhs2 = 3 * w * (wm * (e @ j) + (1 - wm / 2) * eF)
        sig = int(e @ fl.nu)
        c, s = np.cos(k * sig), 1j * np.sin(k * sig)
        a11, a12, a21, a22 = c - 1 + wp, s, s, c - 1 + wm
        det = a11 * a22 - a12 * a21
        R1, R2 = np.fft.fft(rhs1), np.fft.fft(rhs2)
        p = np.fft.ifft((a22 * R1 - a12 * R2) / det).real
        m = np.fft.ifft((a11 * R2 - a21 * R1) / det).real
        f[i] = p + m
    fstar = np.array([np.roll(f[i], -int(E[i] @ fl.nu)) for i in range(9)])  # f*_i(n) = f_i(n + sigma_i)
    return f, fstar, F, u


def segments(fl, r, fstar):
    """Links as (start n, sigma, value_nn, value_tt) per unit area weight 1/k (kinetic + bond)."""
    k = np.sqrt((fl.nu**2).sum())
    nh = fl.nu / k
    th = np.array([-nh[1], nh[0]])
    psi = 1 - np.exp(-r)
    out = []
    nn = np.arange(fl.n)
    for i in range(1, 9):
        e = E[i]
        sig = int(e @ fl.nu)
        en, et = e @ nh, e @ th
        out.append((nn, sig, en * en * fstar[i], et * et * fstar[i]))
    for e, w in fl.stencil:
        sig = int(e @ fl.nu)
        en, et = e @ nh, e @ th
        v = 0.5 * fl.g * w * psi * np.roll(psi, -sig)
        out.append((nn, sig, en * en * v, et * et * v))
    return out, k


def window_integrals(segs, k, L, U, n):
    """Zeroth and first moments over z in [L, U) (z = n/k) of P_nn and P_tt, links spread uniformly."""
    I0 = np.zeros(2)
    I1 = np.zeros(2)
    for nn, sig, vnn, vtt in segs:
        for shift in (-n, 0, n):  # periodic images
            a = (nn + shift) / k
            b = (nn + shift + sig) / k
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            for c, v in enumerate((vnn, vtt)):
                wgt = v / k
                if sig == 0:
                    inside = (a >= L) & (a < U)
                    I0[c] += wgt[inside].sum()
                    I1[c] += (wgt * a)[inside].sum()
                else:
                    cl, ch = np.clip(lo, L, U), np.clip(hi, L, U)
                    frac = (ch - cl) / (hi - lo)
                    I0[c] += (wgt * frac).sum()
                    I1[c] += (wgt * frac * 0.5 * (cl + ch)).sum()
    return I0, I1


def pnn_profile(segs, k, n):
    """P_nn on the cells between consecutive lines (must be constant in a steady state)."""
    prof = np.zeros(n)
    for nn, sig, vnn, _ in segs:
        if sig == 0:
            continue
        for d in range(abs(sig)):
            cell = np.mod(nn + (d if sig > 0 else -d - 1), n)
            np.add.at(prof, cell, vnn / k / (abs(sig) / k))
    return prof


def smoothed_profiles(segs, r, k, n, S=16, width=1):
    """P_nn - P_tt and rho on a fine periodic grid (S cells per line spacing 1/k), averaged over `width`
    line spacings (a box that removes the bulk lattice structure; moments of the interface excess are kept).
    Deltas (links along the interface, node masses) are split between the two cells next to their line."""
    N = n * S
    dz = 1 / (k * S)
    g = np.zeros(N)
    rho = np.zeros(N)
    for nn, sig, vnn, vtt in segs:
        v = (vnn - vtt) / k
        if sig == 0:
            idx = (nn * S) % N
            np.add.at(g, idx, 0.5 * v / dz)
            np.add.at(g, (idx - 1) % N, 0.5 * v / dz)
        else:
            a = np.minimum(nn, nn + sig) * S
            length = abs(sig) * S
            for d in range(length):
                np.add.at(g, (a + d) % N, v / (length * dz))
    idx = (np.arange(n) * S) % N
    np.add.at(rho, idx, 0.5 * r / k / dz)
    np.add.at(rho, (idx - 1) % N, 0.5 * r / k / dz)
    box = np.zeros(N)
    box[: width * S] = 1 / (width * S)
    box = np.roll(box, -(width * S) // 2)
    conv = lambda x: np.fft.ifft(np.fft.fft(x) * np.fft.fft(box)).real  # noqa: E731
    zc = (np.arange(N) + 0.5) * dz  # cell centres
    return zc, conv(g), conv(rho), dz


def excess_moment(zc, g, rho, dz, z0, z1, k, n, r, ut, edge=3.0, gap=6.0):
    """sigma and first moment about the equimolar surface of the excess of g = P_nn - P_tt over the bulk
    fields of each phase extended to the equimolar surface. Bulk: g = C - rho u_t(z)^2 (convective stress of a
    tangential flow, linear u_t fitted on the bulk lines of each side), C from the window edges."""
    win = (zc >= z0) & (zc < z1)
    z0, z1 = zc[win].min() - dz / 2, zc[win].max() + dz / 2  # exact cell edges of the window
    zl, zv = win & (zc < z0 + edge), win & (zc >= z1 - edge)
    rl, rv = rho[zl].mean(), rho[zv].mean()
    ze = z0 + (rho[win].sum() * dz - rv * (z1 - z0)) / (rl - rv)
    lines = np.arange(int(np.ceil(z0 * k)), int(np.floor(z1 * k)))
    zlin = lines / k
    utl = ut[lines % n]
    fits = []
    for lo, hi in ((z0, ze - gap), (ze + gap, z1)):
        m = (zlin >= lo) & (zlin <= hi)
        fits.append(np.polyfit(zlin[m], utl[m], 1))
    ul = np.polyval(fits[0], zc)
    uv = np.polyval(fits[1], zc)
    Cl = (g[zl] + rl * ul[zl] ** 2).mean()
    Cv = (g[zv] + rv * uv[zv] ** 2).mean()
    gb = np.where(zc < ze, Cl - rl * ul**2, Cv - rv * uv**2)
    gex = (g - gb)[win]
    sig = gex.sum() * dz
    M = ((zc[win] - ze) * gex).sum() * dz
    return sig, M, ze


def interface_moment(normal, lam, f_shift=0.0, n_phys=48, taup=1.0, width=1):
    q = lam / (taup - 0.5)
    kk = np.hypot(*normal)
    n = int(round(n_phys * kk))
    kw = {kq: v for kq, v in cp.KW.items() if kq != "stencil"}
    fl = Flat(normal, n, lam, q=q, **kw, stencil=cp.KW.get("stencil", "0"))
    r, J, res = fl.solve()
    if f_shift:
        r, J, res = fl.solve(r, J, mass=r.sum() + f_shift * 2 * (r.max() - r.min()) / kk)
    if res > 1e-10:
        return None
    f, fstar, F, u = populations(fl, r, J, taup)
    chk = dict(mass=float(np.abs(f.sum(0) - r).max()),
               mom=float(np.abs(np.einsum("ia,in->an", E, f) + F / 2 - q * J).max()))
    segs, k = segments(fl, r, fstar)
    pn = pnn_profile(segs, k, n)
    chk["pnn_var"] = float(pn.max() - pn.min())
    # interface with liquid on the low side: window from the liquid centre to the vapour centre
    ic = int(np.argmax(r))
    zc, g, rho, dz = smoothed_profiles(segs, r, k, n, width=width)
    nh = fl.nu / k
    ut = np.array([-nh[1], nh[0]]) @ u
    shift = ic / k  # rotate so that the window does not wrap
    zc2 = np.mod(zc - shift, n / k)
    order = np.argsort(zc2)
    r2 = np.roll(r, -ic)
    ut2 = np.roll(ut, -ic)
    sig_v, M, ze = excess_moment(zc2[order], g[order], rho[order], dz, 0.0, n / (2 * k), k, n, r2, ut2)
    chk["bulk_g"] = 0.0
    out = dict(normal=list(normal), Lambda=lam, theta=float(np.arctan2(normal[1], normal[0])), sigma=float(sig_v),
               M=float(M), zs_minus_ze=float(M / sig_v), **chk)
    return out


def orientation(normal, lam, nshift):
    rows = [interface_moment(normal, lam, f_shift=s / nshift) for s in range(nshift)]
    rows = [x for x in rows if x is not None]
    keys = ("sigma", "M", "zs_minus_ze", "mass", "mom", "pnn_var", "bulk_g")
    o = dict(rows[0])
    for kq in keys:
        o[kq] = float(np.mean([x[kq] for x in rows]))
    o["n_offsets"] = len(rows)
    return o


def amp4(theta, v):
    g = np.linspace(0, np.pi / 4, 4001)
    return 2 * np.trapezoid(np.interp(g, theta, v) * np.cos(4 * g), g) / (np.pi / 4)


if __name__ == "__main__":
    import os
    VAR = os.environ.get("VARIANT", "G-5.5")
    cp.KW = cp.VARIANTS[VAR]
    sigma_L = {"G-5.5": 0.059, "G-5.0": 0.0334, "G-5.8": 0.0760, "stencil6": 0.0650, "stencil8": 0.0780}[VAR]
    allres = []
    for lam in map(float, sys.argv[1:]):
        rows = []
        for nrm in [(1, 0)] + ORIENT_FULL:
            band = nrm in ((1, 0), (1, 1))
            o = orientation(nrm, lam, 8 if band else 2)
            rows.append(o)
            print(f"Lambda {lam} {nrm} th {np.degrees(o['theta']):5.1f} sigma {o['sigma']:.5f} zs-ze {o['zs_minus_ze']:+.4f} "
                  f"M {o['M']:+.3e}  checks: mass {o['mass']:.0e} mom {o['mom']:.0e} Pnn var {o['pnn_var']:.0e}", flush=True)
        rows.sort(key=lambda x: x["theta"])
        th = np.array([x["theta"] for x in rows])
        M4 = amp4(th, np.array([x["M"] for x in rows]))
        s4 = amp4(th, np.array([x["sigma"] for x in rows]))
        z4 = amp4(th, np.array([x["zs_minus_ze"] for x in rows]))
        smean = np.trapezoid(np.interp(np.linspace(0, np.pi / 4, 4001), th, [x["sigma"] for x in rows]), dx=1) / 4000
        print(f"Lambda {lam}: M4 {M4:+.4e}  sigma4 {s4:+.4e} (mean {smean:.4f})  (zs-ze)4 {z4:+.4f}  "
              f"A_res predicted -M4/sigma: {-M4 / sigma_L:+.4f} (Laplace sigma), {-M4 / smean:+.4f} (virial)")
        allres.append(dict(Lambda=lam, rows=rows, M4=M4, sigma4=s4, z4=z4, sigma_mean=smean,
                           A_res_pred_laplace=-M4 / sigma_L, A_res_pred_virial=-M4 / smean))
    out = ROOT / ("data/closure/layer_moment.json" if VAR == "G-5.5" else f"data/closure/layer_moment_{VAR}.json")
    old = json.load(open(out)) if out.exists() else []
    old = [o for o in old if all(abs(o["Lambda"] - r["Lambda"]) > 1e-9 for r in allres)] + allres
    json.dump(old, open(out, "w"), indent=1)
