"""3D analogue of stokes_mode.py: axisymmetric Stokes flow of degree l (the radial structure is the
same for every m, so it holds for the cubic harmonic of degree 4) outside a spherical interface layer.
Interface data: normal mass fluxes m_l, m_v (coefficient of P_l) and tangential velocities t_l, t_v
(coefficient of dP_l/dtheta). Layer: isotropic surface stress T = sigma + T4 P_l, no excess shear.
Jump conditions: [S_rr] = T kappa, kappa = (2 + (l-1)(l+2) a P_l)/R;  [S_rt] = -(1/R) dT/dtheta.
Output: a (deformation coefficient of P_l) in terms of the data, with t_l, t_v eliminated."""
import sympy as sp

r, R, th, nu, sig = sp.symbols("r R theta nu sigma", positive=True)
rl, rv = sp.symbols("rho_l rho_v", positive=True)
ml, mv, tl, tv, T4, a = sp.symbols("m_l m_v t_l t_v T_4 a")
l = 4
x = sp.cos(th)
Pl = sp.legendre(l, x)
dPl = sp.diff(Pl, th)


def fields(f, mu):
    G = sp.sin(th) ** 2 * sp.diff(sp.legendre(l, sp.Symbol("x")), sp.Symbol("x")).subs(sp.Symbol("x"), x)
    psi = f * G
    ur = -sp.diff(psi, th) / (r**2 * sp.sin(th))
    ut = sp.diff(psi, r) / (r * sp.sin(th))
    # vector Laplacian (axisymmetric, no swirl)
    lap = lambda g: sp.diff(r**2 * sp.diff(g, r), r) / r**2 + sp.diff(sp.sin(th) * sp.diff(g, th), th) / (r**2 * sp.sin(th))  # noqa: E731
    Lr = lap(ur) - 2 * ur / r**2 - 2 * sp.diff(ut * sp.sin(th), th) / (r**2 * sp.sin(th))
    Lt = lap(ut) + 2 * sp.diff(ur, th) / r**2 - ut / (r**2 * sp.sin(th) ** 2)
    # p = Pc(r) P_l: from the theta equation dp/dtheta = r mu Lt
    Pc = sp.simplify(sp.simplify(r * mu * Lt) / dPl)
    p = Pc * Pl
    chk = sp.simplify(sp.diff(p, r) - mu * Lr)
    assert chk == 0, chk
    srr = -p + 2 * mu * sp.diff(ur, r)
    srt = mu * (r * sp.diff(ut / r, r) + sp.diff(ur, th) / r)
    return ur, ut, srr, srt


A, B, C, D = sp.symbols("A B C D")
ur_l, ut_l, srr_l, srt_l = fields(A * r ** (l + 1) + B * r ** (l + 3), rl * nu)
ur_v, ut_v, srr_v, srt_v = fields(C * r ** (-l) + D * r ** (2 - l), rv * nu)
coef = lambda e, basis: sp.simplify((e / basis).subs(r, R))  # noqa: E731
eqs = [
    sp.Eq(coef(ur_l, Pl), ml / rl), sp.Eq(coef(ur_v, Pl), mv / rv),
    sp.Eq(coef(ut_l, dPl), tl), sp.Eq(coef(ut_v, dPl), tv),
]
sol = sp.solve(eqs, [A, B, C, D], dict=True)[0]
J = sp.simplify(coef(srr_v - srr_l, Pl).subs(sol))
K = sp.simplify(coef(srt_v - srt_l, dPl).subs(sol))
print("R [S_rr]_l =", sp.expand(sp.simplify(R * J)))
print("R [S_rt]_l =", sp.expand(sp.simplify(R * K)))
# jump conditions: R J = sigma (l-1)(l+2) a + 2 T4 ; R K = -T4
s = sp.solve([sp.Eq(R * J, sig * (l - 1) * (l + 2) * a + 2 * T4), sp.Eq(R * K, -T4)], [a, tl], dict=True)[0]
aa = sp.simplify(s[a].subs({mv: ml}))
print("a (m_l = m_v = m) =", sp.factor(aa))
print("a general =", sp.factor(sp.simplify(s[a])))

# With the non-symmetric layer excess Q = e(Sigma_theta r) (Herring torque; P = e(Sigma_r theta) = 0):
#   [S_rr] = (18 sigma a + 2 T4 + 20 Q4)/R ,  [S_rt] = -(T4 + Q4)/R   (degree 4; Wulff check: Q4 = -T4 gives a = T4/sigma)
Q4, s_ = sp.symbols("Q_4 s")
s2 = sp.solve([sp.Eq(R * J, sig * 18 * a + 2 * T4 + 20 * Q4), sp.Eq(R * K, -(T4 + Q4)), sp.Eq(tv - tl, s_)], [a, tl, tv], dict=True)[0]
print("a with Q, slip s = t_v - t_l, m_l = m_v = m:")
print("  a =", sp.collect(sp.expand(sp.simplify(s2[a].subs({mv: ml}))), [ml, s_, T4, Q4]))
