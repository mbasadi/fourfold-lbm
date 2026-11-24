"""Steady BGK + Guo at rest: f_i = K(D_i) g_i with K(D) = 1/(e^D - lambda), lambda = 1 - omega.
Momentum condition sum_i e_i f_i + F/2 = 0 expanded in D = e.grad.
Returns the coefficients b_m of K and the order-n combination kappa_n multiplying sum_i w_i e_i (e_i.grad)^n rho
after substituting F = c_s^2 grad rho at leading order."""

import sympy as sp

D, w = sp.symbols("D omega", positive=True)
lam = 1 - w
K = 1 / (sp.exp(D) - lam)
ser = sp.series(K, D, 0, 8).removeO()
b = [sp.simplify(ser.coeff(D, m)) for m in range(8)]
tau = sp.symbols("tau", positive=True)
for m in range(7):
    print(m, sp.factor(sp.simplify(b[m].subs(w, 1 / tau))))
# kappa_n = omega*b_n (rho part, odd n) + (1 - omega/2)*b_{n-1} (force part with F = c_s^2 grad rho, 3 c_s^2 = 1)
kap = {}
for n in (1, 3, 5):
    k = sp.simplify((w * b[n] + (1 - w / 2) * b[n - 1]).subs(w, 1 / tau))
    kap[n] = sp.factor(k)
    print(f"kappa_{n}(tau) =", kap[n], "  /tau ->", sp.factor(sp.simplify(k / tau)))
