"""Rows of Table III (large drops, node-centered, both viscosities) and its summary statistics, from
data/closure/symmetric_drops.json. Prints LaTeX."""
import json,numpy as np
F=json.load(open('data/closure/symmetric_drops.json'))['fits']
g=lambda G,L,s:[f for f in F if f['G']==G and f['set']==s and abs(f['Lambda']-L)<1e-3][0]
def v(o,k):
    x,e=o[k]*1e4,o[k+'_se']*1e4
    if e>=.95: return f"${x:.1f}({round(e*10)})$" if e<9.95 else f"${x:.0f}$"
    return f"${x:.1f}({max(1,round(e*10))})$"
nm={.125:'$1/8$',.1667:'$1/6$',.25:'$1/4$',.35:'$0.35$',.5:'$0.5$'}
rows=[];sl=[]
for G,Ls in((-5.5,(.125,.1667,.25,.35)),(-5.0,(.125,.1667,.25)),(-5.8,(.1667,.25,.35,.5))):
    rows.append(r"\multicolumn{9}{l}{$G=%.1f$}\\"%G)
    for L in Ls:
        a,b,c=(g(G,L,s) for s in('tau1','tau2','slow'));sl.append(c)
        lo,hi=c['B_R3']*1e4,c['B_R32']*1e4
        rows.append(" & ".join([nm[L],v(a,'B_quad'),v(b,'B_quad'),v(c,'B_quad'),f"${lo:.1f}$, ${hi:.1f}$",f"${c['B_flux_pred']*1e4:.1f}$",v(c,'m0_quad'),f"${c['m0_pred']*1e4:.1f}$",v(c,'res_quad')])+r"\\")
tab="\n".join(rows).replace('$-0.0(','$0.0(');print(tab)
B=np.array([c['B_quad'] for c in sl]);P=np.array([c['B_flux_pred'] for c in sl]);m=np.array([c['m0_quad'] for c in sl]);q=np.array([c['m0_pred'] for c in sl])
print('B-P',((B-P)*1e4).round(2),'fit',np.polyfit(P,B,1)*[1,1e4],'m',((m-q)*1e4).round(2),np.polyfit(q,m,1)*[1,1e4],'rel',(abs(B-P)/abs(P)).round(2),'corr',np.corrcoef(B,P)[0,1])
print('form',[(round((c['B_R32']-c['B_quad'])*1e4,2),round((c['B_R3']-c['B_quad'])*1e4,2)) for c in sl],'noR20',[round((c['B_quad_no_R20']-c['B_quad'])*1e4,2) for c in sl])
print('nsig',((B-P)/np.array([c['B_quad_se'] for c in sl])).round(1))

