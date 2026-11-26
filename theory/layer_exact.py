"""Exact layer balance of a steady two-dimensional drop (mode 4), checked symbolically.

Steady momentum balance d_j Sigma_ij = 0 in polar coordinates, any (possibly non-symmetric) stress:
    E_r = d_r S_rr + (1/r) d_t S_tr + (S_rr - S_tt)/r = 0
    E_t = d_r S_rt + (1/r) d_t S_tt + (S_rt + S_tr)/r = 0
Weighted forms (exact):
    r E_r     = d_r(r S_rr) + d_t S_tr - S_tt
    r E_t     = d_r(r S_rt) + d_t S_tt + S_tr
    r^2 E_t   = d_r(r^2 S_rt) + r d_t S_tt + r (S_tr - S_rt)
Integrating each across the layer along rays, with the bulk fields of the two phases extended to a fixed
circle r = R and excesses T~ = int dS_tt dr, Q~ = int dS_tr dr, M~ = int (r - R) dS_tt dr, gives exactly
    R [S_rr] = T~ - d_t Q~                         (N)
    R [S_rt] = -d_t T~ - Q~                        (S)
    R^2 [S_rt] = -d_t (R T~ + M~)   (symmetric)    (S2)
so Q~ = d_t M~ / R for a symmetric stress. The deformation enters through T~ and M~: an interface displaced
by d(theta) = a R cos 4theta from the circle has T~ = T - (sigma/R) d and M~ = sigma (d + z_s), where z_s is the
position of the surface of tension relative to the displaced (equimolar) surface.
With the two-phase Stokes outer flow, R J4 = -2 nu [4 M + S], R K4 = -2 nu [M + 4 S] (M = m_l + m_v,
S = rho_l t_l + rho_v t_v), eliminating S and solving for a:
    a4 = -nu (m_l + m_v)/(2 sigma) - Z4 / (sigma R),   Z = sigma z_s   (cos 4theta amplitude Z4).
The tension anisotropy T4 cancels exactly, at every order in the layer width. This script checks the weighted
identities and the elimination."""
import sympy as sp

r, t = sp.symbols("r theta", positive=True)
Srr, Srt, Str, Stt = [sp.Function(n)(r, t) for n in ("Srr", "Srt", "Str", "Stt")]
Er = sp.diff(Srr, r) + sp.diff(Str, t) / r + (Srr - Stt) / r
Et = sp.diff(Srt, r) + sp.diff(Stt, t) / r + (Srt + Str) / r
assert sp.simplify(r * Er - (sp.diff(r * Srr, r) + sp.diff(Str, t) - Stt)) == 0
assert sp.simplify(r * Et - (sp.diff(r * Srt, r) + sp.diff(Stt, t) + Str)) == 0
assert sp.simplify(r**2 * Et - (sp.diff(r**2 * Srt, r) + r * sp.diff(Stt, t) + r * (Str - Srt))) == 0

# mode-4 elimination
a, R, sig, T4, Z4, nu, M, S = sp.symbols("a R sigma T4 Z4 nu M S")
d4 = a * R                      # displacement amplitude of the equimolar surface (cos 4theta)
Tt4 = T4 - sig * d4 / R         # cos amplitude of T~
Mt4 = sig * d4 + Z4             # cos amplitude of M~
Qt4 = -4 * Mt4 / R              # sin amplitude of Q~ = d_t M~ / R
J4 = (Tt4 - 4 * Qt4) / R        # (N): -d_t(Q4 sin 4t) = -4 Q4 cos 4t
K4 = (4 * Tt4 - Qt4) / R        # (S): -d_t(T4 cos 4t) = 4 T4 sin 4t
sol = sp.solve([sp.Eq(R * J4, -2 * nu * (4 * M + S)), sp.Eq(R * K4, -2 * nu * (M + 4 * S))], [a, S], dict=True)[0]
print("a4 =", sp.simplify(sol[a]))
assert sp.simplify(sol[a] - (-nu * M / (2 * sig) - Z4 / (sig * R))) == 0
print("checked: a4 = -nu (m_l + m_v)/(2 sigma) - Z4/(sigma R); T4 cancels")
