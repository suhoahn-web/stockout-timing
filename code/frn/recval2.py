"""Recovery bias on REAL uncensored days, pseudo-censored at cutoffs drawn from the REAL so_hour distribution
of recoverable stockout days (share >= 0.15). Profiles: global per series (current) vs per series x weekday
(Huber et al. 2019-style refinement) vs shrunk (blend with category profile). Reports sum ratio rec/actual and
MdAPE by share band, i.e. by how much of the day was observed."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, numpy as np, pandas as pd
sys.path.insert(0,_ROOT + '/code/frn'); import frn_pilot as fp
df=fp.recover(pd.read_parquet(_ROOT + '/data/frn_sub.parquet'))
hc=[f'h{h}' for h in range(16)]
tr=(df.dt<fp.SPLIT)&(df.censored==0); df['dow']=df.dt.dt.dayofweek
def norm(p): return p.div(p.sum(1).replace(0,np.nan),axis=0)
pg=norm(df[tr].groupby('series')[hc].sum()).fillna(1/16)
pd_=norm(df[tr].groupby(['series','dow'])[hc].sum())
pc=norm(df[tr].groupby('third_category_id')[hc].sum()).fillna(1/16)
cnt=df[tr].groupby('series').size()
real_c=df.so_hour[(df.censored==1)&(df.rec_ok==1)].values
te=df[(df.censored==0)&(df.sales>0)].copy()
rng=np.random.default_rng(0); c=rng.choice(real_c,len(te))
H=te[hc].values; obs=np.where(np.arange(16)[None,:]<c[:,None],H,0).sum(1)
def shr(P): cb=np.concatenate([np.zeros((len(P),1)),np.cumsum(P,1)],1); return cb[np.arange(len(P)),c]
Pg=pg.loc[te.series].values
Pd=pd_.reindex(pd.MultiIndex.from_arrays([te.series,te.dow])).values; Pd=np.where(np.isfinite(Pd),Pd,Pg)
Pc=pc.loc[te.third_category_id].values
w=(cnt.reindex(te.series).values/(cnt.reindex(te.series).values+50))[:,None]; Ps=w*Pg+(1-w)*Pc
act=te.sales.values; out=[]
for name,P in [('global',Pg),('weekday',Pd),('shrunk',Ps)]:
    sh=shr(P); ok=sh>=0.15; rec=np.where(ok,np.maximum(obs/np.where(ok,sh,1),obs),np.nan)
    band=pd.cut(sh,[0.15,0.3,0.5,0.7,0.9,1.01])
    d=pd.DataFrame(dict(rec=rec,act=act,band=band,ape=np.abs(rec-act)/act))[ok]
    g=d.groupby('band',observed=True)
    r=pd.DataFrame(dict(n=g.size(),ratio=g.rec.sum()/g.act.sum(),mdape=g.ape.median())); r['profile']=name
    r.loc['ALL']=[len(d),d.rec.sum()/d.act.sum(),d.ape.median(),name]; out.append(r)
o=pd.concat(out); print(o.round(3).to_string()); o.to_csv(sys.argv[1])
