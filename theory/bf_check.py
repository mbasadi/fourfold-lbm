import numpy as np, curved
from flat1d import psi, G
lam=0.25; q=0.5
def run(deg):
    th0=np.radians(deg)
    cv=curved.Curved(th0,lam,q=q).family(Jn0=0.0); fs=cv.fs
    cv.window=lambda: np.ones(fs.n)
    C=cv.source(); n=fs.n; z0=cv.z0
    def interp(f, phi):
        F=np.fft.fft(f); return np.real(np.exp(1j*np.outer(np.atleast_1d(phi), fs.kk))@F)/fs.n
    def fields_at(x, R):
        rr=np.linalg.norm(x); th=np.arctan2(x[1],x[0]); phi=rr-R+z0; d=th-th0
        r=interp(cv.r0,phi)[0]+d*interp(cv.dr,phi)[0]
        J=np.array([interp(cv.J0[k],phi)[0]+d*interp(cv.dJ[k],phi)[0] for k in range(2)])
        return r,J
    def force_curved(x,R):
        r,_=fields_at(x,R); acc=np.zeros(2)
        for e,w in fs.stencil: acc+=w*e*psi(fields_at(x+e,R)[0])
        return -G*psi(r)*acc
    def ab(y,i,R):
        r,J=fields_at(y,R); F=force_curved(y,R); e=fs.E[i]
        eJ,eF=e@J,e@F; u=q*J/r
        return 3*(eF+eJ), r+(9*eJ*eF-3*J@F)/r*lam + r*(4.5*(e@u)**2-1.5*u@u)
    def resid(x,R):
        mom=np.zeros(2); mas=0.0
        for i in range(9):
            e=fs.E[i]; a0,b0=ab(x,i,R); ap,bp=ab(x+e,i,R); am,bm=ab(x-e,i,R)
            mom+=fs.W[i]*e*((2*a0+ap+am)/4-(bp-bm)/2); mas+=fs.W[i]*((ap-am)/4+(2*b0-bp-bm)/2)
        return mas, mom-fields_at(x,R)[1]
    nh=np.array([np.cos(th0),np.sin(th0)])
    for R in (200.0,800.0):
        print("deg",deg,"R",R)
        for d in (-3,-1,0,1,3):
            x=np.round((R+d)*nh); phi=np.linalg.norm(x)-R+z0
            mas,mom=resid(x,R)
            Cm=interp(C[:n],phi)[0]; Cx=interp(C[n:2*n],phi)[0]; Cy=interp(C[2*n:],phi)[0]
            print(f"  d {phi-z0:+.2f}: R*resid mass {R*mas:+.5f} mom ({R*mom[0]:+.5f},{R*mom[1]:+.5f}) | C mass {Cm:+.5f} mom ({Cx:+.5f},{Cy:+.5f})", flush=True)
run(9.07)
