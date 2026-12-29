"""Symbolic proof of Proposition 1 (manuscript Sec. III): solve the pair equations, write
c = cosh D, s = sinh D in terms of T = tanh(D/2), and check that the population m and the mass
term take the stated forms, in which q = 1/omega_- - 1/2 enters only through J = j/q and S = S+/q.

Symbols: Sm = 3w e.F (odd Guo part), Em = 3w e.j, Sp = even Guo part S_i, E2 = quadratic equilibrium E_i.
"""

import sympy as sp

c, s, w, rho, Sm, Sp, Em, E2, lam, q, T = sp.symbols("c s w rho Sm Sp Em E2 Lambda q T")
a, b = sp.Rational(1, 2) + lam / q, q + sp.Rational(1, 2)  # 1/omega_+, 1/omega_-
wp, wm = 1 / a, 1 / b
p, m = sp.symbols("p m")
sol = sp.solve(
    [
        sp.Eq((c - 1 + wp) * p + s * m, wp * (w * rho + E2) + (1 - wp / 2) * Sp),
        sp.Eq(s * p + (c - 1 + wm) * m, wm * Em + (1 - wm / 2) * Sm),
    ],
    [p, m],
    dict=True,
)[0]
sub = {c: (1 + T**2) / (1 - T**2), s: 2 * T / (1 - T**2)}
m_t = sp.simplify(sol[m].subs(sub))
mass_t = sp.simplify(((c - 1) * sol[p] + s * sol[m]).subs(sub))

# claimed forms, with Em = q*3w e.J and Sp = q*S_hat, i.e. Y = Em + q*Sm = q*3w e.(J + F)
Y = Em + q * Sm
r_times_w = (Y / q - 2 * T * (w * rho + E2) - 2 * lam * T * Sp / q) / (
    1 - 4 * lam * T**2
)  # w_i r_i
m_claim = (2 * q + 1) / 2 * r_times_w - Y / (
    2 * q
)  # so that sum e m + F/2 - j = (q+1/2)(sum w e r - J)
mass_claim = 2 * q * T * r_times_w  # so that the mass condition is sum w T r = 0

assert sp.simplify(m_t - m_claim) == 0
assert sp.simplify(mass_t - mass_claim) == 0
print("Proposition 1: population m and mass term agree with the closed form.")
