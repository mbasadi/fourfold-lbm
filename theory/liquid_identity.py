"""A without Stokes flow in the vapour. Interior (liquid) mode-4 Stokes flow with u_r = U cos4t, u_t = V sin4t at r = R:
R S_rr,l = mu (a_U U + a_V V) cos4t (+ const), R S_rt,l = mu (b_U U + b_V V) sin4t. Layer conditions (fixed circle, part 7):
  R[S_rr]_4 = T4 + 15 sigma a + 16 Z4/R,   R[S_rt]_4 = 4 T4 + 4 Z4/R,   [.] = vapour - liquid at r = R.
Eliminate V (and check whether T4 cancels): a in terms of U = m_l/rho_l, the vapour stresses and Z4."""
import sympy as sp
r, t, R, mu, U, V = sp.symbols("r theta R mu U V", positive=True)
A1, A2 = sp.symbols("A1 A2")
n = 4
psi = (A1 * r**n + A2 * r**(n + 2)) * sp.sin(n * t)      # stream function, regular at r = 0
ur = sp.diff(psi, t) / r
ut = -sp.diff(psi, r)
sol = sp.solve([sp.Eq(ur.subs(r, R), U * sp.cos(n * t)), sp.Eq(ut.subs(r, R), V * sp.sin(n * t))], [A1, A2], dict=True)[0]
ur, ut = sp.simplify(ur.subs(sol)), sp.simplify(ut.subs(sol))
# pressure from Stokes: grad p = mu lap u ; for psi = A2 r^(n+2) sin, p = -4 mu (n+1) A2 r^n cos(n t) (check below)
P = sp.Symbol("P")
p = P * r**n * sp.cos(n * t)
# check Stokes radial and tangential equations
lap = lambda f: sp.diff(f, r, 2) + sp.diff(f, r) / r + sp.diff(f, t, 2) / r**2  # noqa: E731
er = mu * (lap(ur) - ur / r**2 - 2 * sp.diff(ut, t) / r**2) - sp.diff(p, r)
et = mu * (lap(ut) - ut / r**2 + 2 * sp.diff(ur, t) / r**2) - sp.diff(p, t) / r
Ps = sp.solve(sp.simplify(er.subs({r: 1, t: 0})), P)[0]
p = p.subs(P, Ps); er = er.subs(P, Ps); et = et.subs(P, Ps)
assert sp.simplify(er) == 0 and sp.simplify(et) == 0
Srr = -p + 2 * mu * sp.diff(ur, r)
Srt = mu * (r * sp.diff(ut / r, r) + sp.diff(ur, t) / r)
cr = sp.simplify((R * Srr.subs(r, R)) / sp.cos(n * t))
ct = sp.simplify((R * Srt.subs(r, R)) / sp.sin(n * t))
print("R S_rr,l =", sp.expand(cr), "  (cos 4theta)")
print("R S_rt,l =", sp.expand(ct), "  (sin 4theta)")
sig, T4, Z4, a, Nv, Sv = sp.symbols("sigma T4 Z4 a N_v S_v")   # N_v = R S_rr,v (cos4), S_v = R S_rt,v (sin4)
eqs = [sp.Eq(Nv - cr, T4 + 15 * sig * a + 16 * Z4 / R), sp.Eq(Sv - ct, 4 * T4 + 4 * Z4 / R)]
s = sp.solve(eqs, [a, V], dict=True)[0]
print("a4 =", sp.simplify(sp.expand(s[a])))
print("T4 coefficient in a4:", sp.simplify(sp.diff(s[a], T4)))
