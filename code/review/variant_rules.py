import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
# Variant panels: within-run comparisons + out-of-sample rules fixed in DESIGN.md Addendum
# H-scale(c=0.05): U2 if scale>=0.05 else TKFlog ; H-fix: U2 if u_full>=0.05 else TKFlog
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
O=_ROOT + '/results/review/'
run=sys.argv[1]
r=pd.read_parquet(O+run+'.rows.parquet'); ss=pd.read_csv(O+run+'.series_stats.csv',index_col=0)
taus=sorted({c.split('_')[1] for c in r.columns if c.startswith('U2_')},key=float)
meths=sorted({c.rsplit('_',1)[0] for c in r.columns if '_' in c and c.split('_')[-1] in taus})
g=r.groupby('series')
def holm(p):
    p=np.asarray(p);o=np.argsort(p);m=len(p);adj=np.empty(m);run_=0
    for i,j in enumerate(o): run_=max(run_,min(1,(m-i)*p[j]));adj[j]=run_
    return adj
out=[]
ser_scale=ss['scale'].reindex(r.series).values; ser_u=ss['u_full'].reindex(r.series).values
for t in taus:
    for name,gate in [('Hscale',ser_scale>=0.05),('Hfix',ser_u>=0.05)]:
        r[f'{name}_{t}']=np.where(gate,r[f'U2_{t}'],r[f'TKFlog_{t}'])
allm=meths+['Hscale','Hfix']
for base in ['U2','TKFlog','U0']:
    ps=[];rows=[]
    for m in allm:
        if m==base: continue
        for t in taus:
            a=r[f'{m}_{t}'].mean(); b=r[f'{base}_{t}'].mean()
            sm=r.groupby('series')[[f'{m}_{t}',f'{base}_{t}']].mean(); d=sm.iloc[:,0]-sm.iloc[:,1]
            p=wilcoxon(d[d!=0]).pvalue if (d!=0).sum()>10 else 1.0
            rows.append(dict(base=base,method=m,tau=float(t),cost=a,pct=100*(a/b-1),share_better=(d<0).mean(),p=p))
    df=pd.DataFrame(rows)
    df['p_holm']=df.groupby('method')['p'].transform(holm)
    out.append(df)
res=pd.concat(out); res.to_csv(O+f'varcmp_{run}.csv',index=False)
lv=r[[f'{m}_{t}' for m in allm for t in taus]].mean()
print(run,'mean cost'); print(pd.DataFrame({t:[lv[f'{m}_{t}'] for m in allm] for t in taus},index=allm).round(4))
for base in ['U2','TKFlog','U0']:
    x=res[res.base==base]
    print('vs',base); print(x.pivot(index='method',columns='tau',values='pct').round(1))
    print(x.assign(s=np.where(x.p_holm<0.05,'*','ns')).pivot(index='method',columns='tau',values='s'))
print('gate shares: scale>=0.05',(ss.scale>=0.05).mean(),' u>=0.05',(ss.u_full>=0.05).mean())
