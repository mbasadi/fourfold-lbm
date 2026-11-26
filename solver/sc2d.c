// 2D D2Q9 Shan-Chen, Guo forcing, BGK. Mirrors torusbench reference solver (z-invariant D3Q19 == D2Q9).
// usage: sc2d L R cx cy steps out.bin [tau] [G] [w0] [rhol] [rhov] [snap_every] [aniso_lambda]
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
static const int ex[9]={0,1,-1,0,0,1,-1,1,-1};
static const int ey[9]={0,0,0,1,-1,1,-1,-1,1};
static const double wq[9]={4./9,1./9,1./9,1./9,1./9,1./36,1./36,1./36,1./36};
int main(int argc,char**argv){
  int L=atoi(argv[1]); double R=atof(argv[2]),cx=atof(argv[3]),cy=atof(argv[4]); long steps=atol(argv[5]); const char*out=argv[6];
  double tau=argc>7?atof(argv[7]):1.0, G=argc>8?atof(argv[8]):-5.5, w0=argc>9?atof(argv[9]):2.853086805802012;
  double rl=argc>10?atof(argv[10]):2.2469301651685667, rv=argc>11?atof(argv[11]):0.055759661281720184;
  long snap=argc>12?atol(argv[12]):0; double lam=argc>13?atof(argv[13]):0.0; // force weights: (1-lam) d2q9 + lam * axis-only(1/3.. second moment kept)
  double wf[9]; for(int i=0;i<9;i++){ double w6=(i>=1&&i<=4)?1./6:0.0; /* axis-only: sum w e e = 2*(1/6)=1/3 ok */ wf[i]=(1-lam)*wq[i]+lam*w6; }
  int nst=0; int sdx[40],sdy[40]; double sw[40]; { const char*st=getenv("FORCE_STENCIL"); int id=st?atoi(st):0;
    double w1,w2,w4=0,w5=0,w8=0; if(id==0){w1=1./3;w2=1./12;} else if(id==6){w1=4./15;w2=1./10;w4=1./120;} else {w1=4./21;w2=4./45;w4=1./60;w5=2./315;w8=1./5040;}
    { const char*mx=getenv("FORCE_MIX"); if(mx){ double a=atof(mx); /* (1-a) D2Q9 + a stencil6: sixth-moment anisotropy scales as 1-a */ w1=(1-a)/3.+a*4./15; w2=(1-a)/12.+a/10.; w4=a/120.; w5=0; w8=0; } }
    for(int dy=-2;dy<=2;dy++)for(int dx=-2;dx<=2;dx++){ int q=dx*dx+dy*dy; double w=q==1?w1:q==2?w2:q==4?w4:q==5?w5:q==8?w8:0; if(w>0){sdx[nst]=dx;sdy[nst]=dy;sw[nst]=w/3.0;nst++;} }
    if(lam!=0){ for(int k=0;k<nst;k++){ int q=sdx[k]*sdx[k]+sdy[k]*sdy[k]; double w6=q==1?1./6:0; sw[k]=(1-lam)*sw[k]+lam*w6; } } }
  int N=L*L; double*f=malloc(sizeof(double)*9*N),*g=malloc(sizeof(double)*9*N);
  double*rho=malloc(sizeof(double)*N),*psi=malloc(sizeof(double)*N),*ux=malloc(sizeof(double)*N),*uy=malloc(sizeof(double)*N),*Fx=malloc(sizeof(double)*N),*Fy=malloc(sizeof(double)*N);
  for(int y=0;y<L;y++)for(int x=0;x<L;x++){ double dx=x-cx,dy=y-cy; dx-=L*floor(dx/L+0.5); dy-=L*floor(dy/L+0.5);
    double d=sqrt(dx*dx+dy*dy)-R; { const char*sl=getenv("SLAB"); if(sl){ int m=atoi(sl); if(m==1) d=fabs(dx)-R; else { double sdiag=(dx+dy)/sqrt(2.0); /* periodic along diagonal with period L/sqrt2 */ double P=L/sqrt(2.0); sdiag-=P*floor(sdiag/P+0.5); d=fabs(sdiag)-R; } } } double r=0.5*(rl+rv)-0.5*(rl-rv)*tanh(2*d/w0); for(int i=0;i<9;i++) f[i*N+y*L+x]=wq[i]*r; }
  double pref=1.0-0.5/tau, itau=1.0/tau;
  /* TRT: tau is tau+, TRT_LAMBDA sets tau- = 1/2 + Lambda/(tau+ - 1/2) */
  double taum=-1; { const char*tl=getenv("TRT_LAMBDA"); if(tl) taum=0.5+atof(tl)/(tau-0.5); }
  const int opp[9]={0,2,1,4,3,6,5,8,7};
  for(long t=0;t<=steps;t++){
    #pragma omp parallel for
    for(int n=0;n<N;n++){ double r=0; for(int i=0;i<9;i++) r+=f[i*N+n]; rho[n]=r; psi[n]=1.0-exp(-r); }
    #pragma omp parallel for
    for(int y=0;y<L;y++){ int yp=(y+1)%L, ym=(y+L-1)%L; for(int x=0;x<L;x++){ int xp=(x+1)%L,xm=(x+L-1)%L; int n=y*L+x;
      double sx=0,sy=0; for(int k=0;k<nst;k++){ int xx=(x+sdx[k]+L)%L, yy=(y+sdy[k]+L)%L; double p=sw[k]*psi[yy*L+xx]; sx+=p*sdx[k]; sy+=p*sdy[k]; }
      Fx[n]=-G*psi[n]*sx; Fy[n]=-G*psi[n]*sy;
      double mx=0,my=0; for(int i=1;i<9;i++){ mx+=ex[i]*f[i*N+n]; my+=ey[i]*f[i*N+n]; }
      ux[n]=(mx+0.5*Fx[n])/rho[n]; uy[n]=(my+0.5*Fy[n])/rho[n]; } }
    if(t==steps || (snap>0 && t%snap==0)){
      char name[512]; if(t==steps) snprintf(name,512,"%s",out); else snprintf(name,512,"%s.%ld",out,t);
      FILE*fp=fopen(name,"wb"); fwrite(rho,8,N,fp); fwrite(ux,8,N,fp); fwrite(uy,8,N,fp); fwrite(Fx,8,N,fp); fwrite(Fy,8,N,fp); fclose(fp);
      if(t==steps) break; }
    #pragma omp parallel for
    for(int y=0;y<L;y++)for(int x=0;x<L;x++){ int n=y*L+x; double r=rho[n],u=ux[n],v=uy[n],fx=Fx[n],fy=Fy[n]; double uu=u*u+v*v, uF=u*fx+v*fy;
      for(int i=0;i<9;i++){ double eu=ex[i]*u+ey[i]*v, eF=ex[i]*fx+ey[i]*fy;
        double feq=wq[i]*r*(1+3*eu+4.5*eu*eu-1.5*uu); double S=wq[i]*pref*(3*(eF-uF)+9*eu*eF);
        double post;
        if(taum>0){ int j=opp[i]; double eu2=ex[j]*u+ey[j]*v, eF2=ex[j]*fx+ey[j]*fy;
          double feq2=wq[j]*r*(1+3*eu2+4.5*eu2*eu2-1.5*uu); double S0=wq[i]*(3*(eF-uF)+9*eu*eF), S2=wq[j]*(3*(eF2-uF)+9*eu2*eF2);
          double fp=0.5*(f[i*N+n]+f[j*N+n]), fm=0.5*(f[i*N+n]-f[j*N+n]), ep=0.5*(feq+feq2), em=0.5*(feq-feq2), Sp=0.5*(S0+S2), Sm=0.5*(S0-S2);
          post=f[i*N+n]-(fp-ep)*itau-(fm-em)/taum+(1-0.5*itau)*Sp+(1-0.5/taum)*Sm; }
        else post=f[i*N+n]-(f[i*N+n]-feq)*itau+S; int xx=(x+ex[i]+L)%L, yy=(y+ey[i]+L)%L; g[i*N+yy*L+xx]=post; } }
    double*tmp=f; f=g; g=tmp;
  }
  return 0; }
