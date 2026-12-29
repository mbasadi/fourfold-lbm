"""Angular dependence of the sixth lattice moment S6(n) = sum_i w_i (e_i.n)^6, which sets the
anisotropic part of the fifth-order term M5 for a density varying along n (Supplemental Material)."""

import sympy as sp

th = sp.symbols("theta")
n2 = (sp.cos(th), sp.sin(th))
E2 = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]
W2 = [sp.Rational(4, 9)] + [sp.Rational(1, 9)] * 4 + [sp.Rational(1, 36)] * 4
s6 = sum(w * (e[0] * n2[0] + e[1] * n2[1]) ** 6 for e, w in zip(E2, W2))
print(
    "D2Q9: S6(theta) =",
    sp.simplify(sp.fu(sp.expand(sp.expand_trig(s6)))),
    "=",
    sp.nsimplify(sp.simplify(s6.rewrite(sp.cos))),
)
print(
    "   check: S6(0) =",
    s6.subs(th, 0),
    " S6(pi/4) =",
    sp.simplify(s6.subs(th, sp.pi / 4)),
)

x, y, z = sp.symbols("x y z")
E3 = [(0, 0, 0)] + [
    tuple(int(a == k) * s for k in range(3)) for a in range(3) for s in (1, -1)
]
E3 += (
    [(a, b, 0) for a in (1, -1) for b in (1, -1)]
    + [(a, 0, b) for a in (1, -1) for b in (1, -1)]
    + [(0, a, b) for a in (1, -1) for b in (1, -1)]
)
W3 = [sp.Rational(1, 3)] + [sp.Rational(1, 18)] * 6 + [sp.Rational(1, 36)] * 12
s63 = sp.expand(sum(w * (e[0] * x + e[1] * y + e[2] * z) ** 6 for e, w in zip(E3, W3)))
# express on the unit sphere through the cubic invariants I4 = x^4+y^4+z^4 and I6 = x^2 y^2 z^2
a, b, c = sp.symbols("a b c")
I4, I6 = x**4 + y**4 + z**4, x**2 * y**2 * z**2
target = sp.expand(
    a * (x**2 + y**2 + z**2) ** 3 + b * I4 * (x**2 + y**2 + z**2) + c * I6
)
sol = sp.solve(sp.Poly(s63 - target, x, y, z).coeffs(), [a, b, c], dict=True)
print("D3Q19: S6(n) = a + b*I4 + c*I6 with", sol)
for name, n in (
    ("<100>", (1, 0, 0)),
    ("<110>", (1 / sp.sqrt(2), 1 / sp.sqrt(2), 0)),
    ("<111>", (1 / sp.sqrt(3),) * 3),
):
    print("   S6", name, "=", sp.nsimplify(s63.subs({x: n[0], y: n[1], z: n[2]})))
