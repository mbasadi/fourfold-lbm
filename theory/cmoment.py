"""Layer moment (surface of tension) of continuous-orientation flat states, from the exact lattice stress.

Populations of a steady state from its fields (pair relations, Fourier space, real link shifts c_i = n.e_i);
each post-collision population f*_i(z) carries momentum e_i over [z, z + c_i], each bond
(G/2) W psi(z) psi(z + c_e) e e over [z, z + c_e]; the link-spread profiles are box convolutions in Fourier
space. The stress then has zero divergence exactly (P_nn constant away from the fans, checked).
Excess of P_nn - P_tt over the bulk fields of each phase (theory/layer_moment.excess_moment) between the
liquid and vapour centres (fans excluded): sigma and M = first moment about the equimolar surface.
Functions: populations(fs, r, J), stress(fs, r, J), moment(fs, r, J, margin)."""
import numpy as np

import layer_moment as lm
from flat1d import E, W, psi


def populations(fs, r, J, taup=1.0):
    q = fs.q
    wp, wm = 1 / taup, 1 / (q + 0.5)
    j = q * J
    u = j / r
    F = fs.force(r)
    f = np.zeros((9, fs.n))
    for i in range(9):
        e, w = E[i], W[i]
        eu, eF = e @ u, e @ F
        Ei = w * r * (4.5 * eu**2 - 1.5 * (u**2).sum(0))
        Sp = w * (9 * eu * eF - 3 * (u * F).sum(0))
        rhs1 = wp * (w * r + Ei) + (1 - wp / 2) * Sp
        rhs2 = 3 * w * (wm * (e @ j) + (1 - wm / 2) * eF)
        x = fs.kk * fs.cs[i]
        c, s = np.cos(x), 1j * np.sin(x)
        a11, a12, a21, a22 = c - 1 + wp, s, s, c - 1 + wm
        det = a11 * a22 - a12 * a21
        R1, R2 = np.fft.fft(rhs1), np.fft.fft(rhs2)
        p = np.fft.ifft((a22 * R1 - a12 * R2) / det).real
        m = np.fft.ifft((a11 * R2 - a21 * R1) / det).real
        f[i] = p + m
    fstar = np.array([np.fft.ifft(np.fft.fft(f[i]) * np.exp(1j * fs.kk * fs.cs[i])).real for i in range(9)])
    chk = dict(mass=float(np.abs(f.sum(0) - r).max()), mom=float(np.abs(np.einsum("ia,in->an", E, f) + F / 2 - j).max()))
    return f, fstar, chk


def box(fs, c):
    k = fs.kk
    with np.errstate(invalid="ignore", divide="ignore"):
        B = (np.exp(1j * k * c) - 1) / (1j * k * c)
    B[np.abs(k * c) < 1e-12] = 1.0
    return B


def stress(fs, r, J, taup=1.0):
    """P_nn, P_tt (link-spread, kinetic + bond) on the grid."""
    f, fstar, chk = populations(fs, r, J, taup)
    nh, th = fs.nh, fs.th
    Pnn = np.zeros(fs.n, complex)
    Ptt = np.zeros(fs.n, complex)
    for i in range(1, 9):
        e = E[i]
        V = np.fft.fft(fstar[i])
        Bx = box(fs, fs.cs[i]) if abs(fs.cs[i]) > 1e-12 else 1.0
        Pnn += (e @ nh) ** 2 * V * Bx
        Ptt += (e @ th) ** 2 * V * Bx
    ps = psi(r)
    P = np.fft.fft(ps)
    for (e, w), mshift in zip(fs.stencil, fs.st_shift):
        c = e @ nh
        V = np.fft.fft(0.5 * fs.g * w * ps * np.fft.ifft(P * mshift).real)
        Bx = box(fs, c) if abs(c) > 1e-12 else 1.0
        Pnn += (e @ nh) ** 2 * V * Bx
        Ptt += (e @ th) ** 2 * V * Bx
    return np.fft.ifft(Pnn).real, np.fft.ifft(Ptt).real, chk


def moment(fs, r, J, margin=8.0, taup=1.0):
    Pnn, Ptt, chk = stress(fs, r, J, taup)
    g = Pnn - Ptt
    z0, z1 = fs.L / 2 + margin, fs.L - margin
    u = fs.q * J / r
    ut = fs.th @ u
    zc = fs.z
    sig, M, ze = lm.excess_moment(zc, g, r, fs.h, z0, z1, 1 / fs.h, fs.n, r, ut)
    win = (zc > z0 + 2) & (zc < z1 - 2)
    chk["pnn_var"] = float(np.ptp(Pnn[win]))
    return dict(sigma=sig, M=M, ze=ze, **chk)
