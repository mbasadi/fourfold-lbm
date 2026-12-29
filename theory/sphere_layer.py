"""Symbolic check of the sphere's closure with the full surface stress (Supplemental Material).
Outer degree-4 Stokes flow in both phases (normal mass flux m Y, tangential velocity t grad_s Y at r = R), layer balance
  R[Sigma_rr] = 18 sigma c + 2 T4,      R[Sigma_rt] = -(T4 + tau),
where T4 is the cubic-harmonic part of the mean tension and tau that of the divergence of the traceless in-plane part D:
the normal balance contains gamma : curvature = 2T/R only (D is traceless), the shear balance div_s gamma = grad_s T + div_s D."""
import sympy as sp

r, R, nu = sp.symbols("r R nu", positive=True)
L = 4


def stresses(pw, m, t, rho):
    A, B = sp.symbols("A B")
    mu = rho * nu
    g = A * r ** pw[0] + B * r ** pw[1]
    h = sp.diff(r**2 * g, r) / r / (L * (L + 1))
    s = sp.solve([g.subs(r, R) - m / rho, h.subs(r, R) - t], [A, B], dict=True)[0]
    g, h = g.subs(s), h.subs(s)
    p = sp.expand(mu * r * (sp.diff(r**2 * sp.diff(h, r), r) / r**2 - L * (L + 1) * h / r**2 + 2 * g / r**2))
    return [sp.expand(sp.simplify((R * q).subs(r, R))) for q in (-p + 2 * mu * sp.diff(g, r), mu * (r * sp.diff(h / r, r) + g / r))]


rl, rv, m, tl, s4, sig, c, T4, tau = sp.symbols("rho_l rho_v m t_l s4 sigma c T4 tau")
I, O = stresses((L - 1, L + 1), m, tl, rl), stresses((-L - 2, -L), m, tl + s4, rv)
sol = sp.solve([O[0] - I[0] - (18 * sig * c + 2 * T4), O[1] - I[1] + T4 + tau], [c, tl], dict=True)[0]
num = sp.collect(sp.expand(sp.simplify(sol[c] * 1080 * (rl + rv) * sig)), [m, T4, tau, s4])
print("1080 (rho_l + rho_v) sigma c =", num)
print("180 nu (rho_l + rho_v) t_l =", sp.expand(sp.simplify(sol[tl] * 180 * nu * (rl + rv))))
want = -(1026 * rl + 1053 * rv) * nu * m - (20 * rl + 40 * rv) * T4 - 180 * nu * rl * rv * s4 + (100 * rl + 80 * rv) * tau
assert sp.simplify(num - want) == 0
