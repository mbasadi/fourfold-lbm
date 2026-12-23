"""Profiles of one through-flux slab (Appendix E, Fig. kinetic_slab): normal (2,1), Lambda = 1/4, G = -5.5,
96 physical lattice units, imposed mean flux J = 2e-4, and the static slab at the same pin.
Usage: python theory/kinetic_slab_profile.py -> data/closure/kinetic_slab_21.npz"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import closure_predict as cp
from fan1d import FanSlab
from flat1d import Flat
KW=cp.VARIANTS["G-5.5"]
normal=(2,1); lam=0.25; n_phys=96; Jn=float(sys.argv[1]) if len(sys.argv)>1 else 2e-4
k=np.sqrt(5); n=int(round(n_phys*k))
fs=FanSlab(normal,n,lam,**KW); fs.A=0.0
r_s,J_s,e=Flat.solve(fs,fs.initial())
c1,_=fs.interfaces(r_s); fs.pin=(c1,r_s[c1])
r,J,A,err=fs.solve_flux(r_s,J_s,0.0,r_s.sum(),Jn)
c1,c2=fs.interfaces(r)
l1=fs.plateau(r,J,c1,-1,(8.0,12.0))[0]; l2=fs.plateau(r,J,c2+1,+1,(8.0,12.0))[0]
print('err',err,'A',A,'c1,c2',c1,c2,'l1,l2',l1,l2,'K',2*Jn/(l1-l2),'rho*',(l1+l2)/2)
Jnorm=fs.nh@J
print('J normal min max',Jnorm.min(),Jnorm.max(), 'n',n)
np.savez(str(Path(__file__).resolve().parents[1] / 'data/closure/kinetic_slab_21.npz'),r=r,r_s=r_s,Jn=Jnorm,phi=fs.phi,A=A,c1=c1,c2=c2,k=k,l1=l1,l2=l2,J=Jn,lam=lam)
