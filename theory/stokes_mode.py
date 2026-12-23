"""Outer problem (part 1: no slip; part 2 at the end: general interface data): two-phase Stokes flow of mode n around a circle of radius R with a phase-change
mass flux m cos(n theta) through the interface (stationary interface).

Liquid r < R (viscosity mu_l, density rho_l), vapor r > R (mu_v, rho_v). Stream function
psi = f(r) sin(n theta): u_r = (n/r) f cos(n theta), u_theta = -f' sin(n theta).
Conditions at r = R: u_r^l = m/rho_l, u_r^v = m/rho_v (cos n theta amplitudes), u_theta continuous,
tangential stress continuous. Output: amplitude of the normal-stress jump
J = sigma_rr^v - sigma_rr^l (= sigma kappa_n), and the implied a_n = R J/((n^2-1) sigma).
"""

import sympy as sp

r, R, th, n = sp.symbols("r R theta n", positive=True)
mu_l, mu_v, rho_l, rho_v, m = sp.symbols("mu_l mu_v rho_l rho_v m", positive=True)
A, B, C, D = sp.symbols("A B C D")
N = 4


def fields(f, mu):
    psi = f * sp.sin(N * th)
    ur = sp.diff(psi, th) / r
    ut = -sp.diff(psi, r)
    # vector Laplacian of u in polar coordinates
    lap = lambda g: sp.diff(g, r, 2) + sp.diff(g, r) / r + sp.diff(g, th, 2) / r**2  # noqa: E731
    Lr = lap(ur) - ur / r**2 - 2 * sp.diff(ut, th) / r**2
    Lt = lap(ut) - ut / r**2 + 2 * sp.diff(ur, th) / r**2
    # pressure: dp/dtheta = r mu L_theta; for mode N, p = P(r) cos(N theta) with -N P = r mu Lt/sin
    P = sp.simplify(-r * mu * (Lt / sp.sin(N * th)) / N)
    p = P * sp.cos(N * th)
    assert sp.simplify(sp.diff(p, r) - mu * Lr) == 0  # consistency of the radial equation
    srr = -p + 2 * mu * sp.diff(ur, r)
    srt = mu * (r * sp.diff(ut / r, r) + sp.diff(ur, th) / r)
    return ur, ut, p, srr, srt


ur_l, ut_l, p_l, srr_l, srt_l = fields(A * r ** (N) + B * r ** (N + 2), mu_l)
ur_v, ut_v, p_v, srr_v, srt_v = fields(C * r ** (-N) + D * r ** (-N + 2), mu_v)
c, s = sp.cos(N * th), sp.sin(N * th)
eqs = [
    sp.Eq(sp.simplify((ur_l / c).subs(r, R)), m / rho_l),
    sp.Eq(sp.simplify((ur_v / c).subs(r, R)), m / rho_v),
    sp.Eq(sp.simplify((ut_l / s).subs(r, R)), sp.simplify((ut_v / s).subs(r, R))),
    sp.Eq(sp.simplify((srt_l / s).subs(r, R)), sp.simplify((srt_v / s).subs(r, R))),
]
sol = sp.solve(eqs, [A, B, C, D], dict=True)[0]
J = sp.simplify(((srr_v - srr_l) / c).subs(r, R).subs(sol))
nu = sp.symbols("nu", positive=True)
Jnu = sp.simplify(J.subs({mu_l: rho_l * nu, mu_v: rho_v * nu}))
print("normal-stress jump amplitude J =", sp.factor(Jnu))
sigma = sp.symbols("sigma", positive=True)
a4 = sp.simplify(R * Jnu / ((N**2 - 1) * sigma))
print("implied a4 = R J/(15 sigma) =", sp.factor(a4), "  (independent of R)")
val = a4.subs({nu: sp.Rational(1, 6), sigma: 0.059, rho_l: 2.27, rho_v: 0.057})
print("numerical: a4 =", sp.N(val), " -> c = a4/m =", sp.N(val / m))


# Part 2: general interface data (normal mass fluxes m_l, m_v; tangential velocities t_l, t_v, all
# extrapolated to r = R); no tangential condition imposed (the interface layer carries the rest).
ml, mv, tl, tv = sp.symbols("m_l m_v t_l t_v")
eqs2 = [
    sp.Eq(sp.simplify((ur_l / c).subs(r, R)), ml / rho_l),
    sp.Eq(sp.simplify((ur_v / c).subs(r, R)), mv / rho_v),
    sp.Eq(sp.simplify((ut_l / s).subs(r, R)), tl),
    sp.Eq(sp.simplify((ut_v / s).subs(r, R)), tv),
]
sol2 = sp.solve(eqs2, [A, B, C, D], dict=True)[0]
sub = {mu_l: rho_l * nu, mu_v: rho_v * nu}
J2 = sp.expand(sp.simplify(R * ((srr_v - srr_l) / c).subs(r, R).subs(sol2).subs(sub)))
K2 = sp.expand(sp.simplify(R * ((srt_v - srt_l) / s).subs(r, R).subs(sol2).subs(sub)))
print("R J4 =", J2)
print("R K4 =", K2)
