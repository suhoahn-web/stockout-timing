import sys, pandas as pd, numpy as np
from scipy.stats import wilcoxon
M=['ORA_oracle','M1_naive','M3a_recover','M4_censored','M5']
for f in sys.argv[1:]:
    r=pd.read_parquet(f)
    cols=[c for c in r.columns if c.endswith('_0.9')]
    if len(cols)<5: continue
    g=r.groupby('series')[[m+'_0.9' for m in M]].mean(); g.columns=M
    rel=g[M[1:]].div(g.ORA_oracle,axis=0)
    print(f)
    print(' pooled inc%',(g.mean()/g.mean().ORA_oracle-1).mul(100).round(1).to_dict())
    print(' median ratio',rel.median().round(3).to_dict())
    for a,b in [('M3a_recover','M1_naive'),('M4_censored','M1_naive'),('M5','M3a_recover')]:
        print(' ',a,'vs',b,'better %.1f%%'%((g[a]<g[b]).mean()*100),'p=%.2g'%wilcoxon(g[a],g[b]).pvalue)
