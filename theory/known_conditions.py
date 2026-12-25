"""Proposition 1 and 2(a) against the published steady conditions (symbolic; every printed difference must be zero):
 - d'Humieres and Ginzburg (2009), Eqs. (16), (19), (24), and the series of Ginzburg, PRE 77, 066704 (2008), Eqs. (39), (40): identical to Proposition 1
   without the quadratic equilibrium and the second-order moment of the source
 - Guo, Zheng, and Shi, PRE 83, 036707 (2011), Eqs. (12a), (12b): together equivalent to the recurrence of Proposition 2(a)
 - Pooley and Furtado (2008): their polynomial vanishes at Lambda = 1/12 for BGK"""
import sympy as sp
x,L,Le,Lo=sp.symbols('x Lambda Lambda_e Lambda_o',positive=True)
T=sp.tanh(x/2); Dbar=sp.sinh(x); D2=2*sp.cosh(x)-2; X=L-sp.Rational(1,4)
gam=Dbar/(1-X*D2); Gam=D2/2/(1-X*D2)                        # d'Humieres-Ginzburg (19), (16)
z=lambda e: sp.simplify(sp.together((e).rewrite(sp.exp)))
print('gamma = 2T/(1-4LT^2):',z(gam-2*T/(1-4*L*T**2)),' Gamma = 2T^2/(1-4LT^2):',z(Gam-2*T**2/(1-4*L*T**2)))
# series of Ginzburg (39)-(40)
def a(N):
    A={1:1,2:1}
    for m in range(3,N+1):
        A[m]=sp.expand(1+2*X*sum(A[n]*sp.binomial(m,n) for n in range(2-(m%2),m-1,2)))
    return A
A=a(9)
s_odd=sum(A[m]*x**m/sp.factorial(m) for m in range(1,10,2)); s_even=sum(A[m]*x**m/sp.factorial(m) for m in range(2,9,2))
print('series odd :',sp.simplify(sp.series(2*T/(1-4*L*T**2),x,0,10).removeO()-s_odd),' even:',sp.simplify(sp.series(2*T**2/(1-4*L*T**2),x,0,9).removeO()-s_even))
print('odd  =',sp.series(2*T/(1-4*L*T**2),x,0,6)); print('even =',sp.series(2*T**2/(1-4*L*T**2),x,0,6))
# momentum and mass conditions, link by link: dHG (24) against ours, linear equilibrium, first-order source
r,cj,cF,w=sp.symbols('rho cj cF w'); t=sp.symbols('t'); den=1-4*L*t**2
g=2*t/den; G=2*t**2/den
Lam=Le*Lo
sub={L:Lam}
ep=w*r; em=3*w*(cj+Lo*cF)
gm=(g*ep-2*Le*G*em).subs(sub); gp=(g*em-2*Lo*G*ep).subs(sub)
J=cj/Lo
ri=((3*(cF+J)-2*t*r)/den).subs(sub)
# momentum: sum c g^- = F = sum 3w c (cF)  <=>  sum w c r_i = J = sum 3 w c (cj/Lo)
print('momentum: (3w cF - g^-) - w (r_i - 3J) =',sp.simplify(3*w*cF-gm-w*(ri-3*J)))
print('mass: g^+ - 2 Lo w T r_i =',sp.simplify(gp-2*Lo*w*t*ri))
# Guo-Zheng-Shi (12a,b) against Prop. 2(a): with u=(F_n+F_{n+1})/2-(rho_{n+1}-rho_n)/3
F=sp.symbols('F0:3'); R=sp.symbols('R0:3')
u=lambda n:(F[n]+F[n+1])/2-(R[n+1]-R[n])/3
e12a=(F[2]-F[0])/2-(R[2]-2*R[1]+R[0])/3; e12b=(F[2]+2*F[1]+F[0])/4-(R[2]-R[0])/6
print('(12a) = u1-u0:',sp.simplify(e12a-(u(1)-u(0))),' (12b) = (u1+u0)/2:',sp.simplify(e12b-(u(1)+u(0))/2))
tau=sp.symbols('tau'); print('Pooley-Furtado S =',sp.factor(tau-6*tau**2+6*tau**3),' = 6 tau[(tau-1/2)^2-1/12]:',sp.expand(tau-6*tau**2+6*tau**3-6*tau*((tau-sp.Rational(1,2))**2-sp.Rational(1,12))))
