"""Drop vs bubble: outer mode-4 Stokes flow with interior phase (rho_i, mu_i = rho_i nu) and exterior phase (rho_e).
Conditions at r = R: u_r = m/rho (outward mass flux m, same on both sides), tangential velocities t_i, t_e.
Layer (fixed circle, exact): R[S_rr]_4 = T4 + 15 sigma a4 + 16 Z4/R, R[S_rt]_4 = 4 T4 + 4 Z4/R, [.] = exterior - interior.
Prints a4 and the fourfold pressures R p4 of each phase at r = R in terms of (U, V) of that phase."""
import sympy as sp
r, t, R, nu = sp.symbols("r theta R nu", positive=True)
lap = lambda f: sp.diff(f, r, 2) + sp.diff(f, r) / r + sp.diff(f, t, 2) / r**2  # noqa: E731
def phase(powers, rho, Ub, Vb):
    a, b = sp.symbols("a b"); mu = rho * nu
    psi = (a * r**powers[0] + b * r**powers[1]) * sp.sin(4 * t)
    ur, ut = sp.diff(psi, t) / r, -sp.diff(psi, r)
    s = sp.solve([sp.Eq(ur.subs(r, R), Ub * sp.cos(4 * t)), sp.Eq(ut.subs(r, R), Vb * sp.sin(4 * t))], [a, b], dict=True)[0]
    ur, ut = ur.subs(s), ut.subs(s)
    P = sp.Symbol("P"); p = P * r**(4 if powers[0] > 0 else -4) * sp.cos(4 * t)
    er = mu * (lap(ur) - ur / r**2 - 2 * sp.diff(ut, t) / r**2) - sp.diff(p, r)
    Ps = sp.solve(sp.simplify(er.subs({r: R, t: 0})), P)[0]; p = p.subs(P, Ps)
    et = mu * (lap(ut) - ut / r**2 + 2 * sp.diff(ur, t) / r**2) - sp.diff(p, t) / r
    assert sp.simplify(et) == 0
    Srr = -p + 2 * mu * sp.diff(ur, r); Srt = mu * (r * sp.diff(ut / r, r) + sp.diff(ur, t) / r)
    N = sp.simplify((R * Srr.subs(r, R)) / sp.cos(4 * t)); S = sp.simplify((R * Srt.subs(r, R)) / sp.sin(4 * t))
    Rp = sp.simplify(R * p.subs(r, R) / sp.cos(4 * t))
    return N, S, Rp
m, ti, te, rhoi, rhoe, sig, T4, Z4, a4 = sp.symbols("m t_i t_e rho_i rho_e sigma T4 Z4 a4")
Ni, Si, Rpi = phase((4, 6), rhoi, m / rhoi, ti)
Ne, Se, Rpe = phase((-4, -2), rhoe, m / rhoe, te)
print("interior: R p4 =", sp.factor(Rpi), "  exterior: R p4 =", sp.factor(Rpe))
eqs = [sp.Eq(Ne - Ni, T4 + 15 * sig * a4 + 16 * Z4 / R), sp.Eq(Se - Si, 4 * T4 + 4 * Z4 / R)]
# eliminate the tangential velocities: solve for a4 and one combination
sol = sp.solve(eqs, [a4, ti], dict=True)[0]
print("a4 =", sp.simplify(sp.expand(sol[a4])), "  (independent of t_e:", sp.simplify(sp.diff(sol[a4], te)) == 0, ")")
