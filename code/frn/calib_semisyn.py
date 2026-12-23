import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os, numpy as np, pandas as pd
sys.path.insert(0,_ROOT + '/code/frn')
import frn_pilot as fp, frn_semisyn_nb as sn
df=sn.build(pd.read_parquet(_ROOT + '/data/frn_sub.parquet'),0); df=fp.recover(df).sort_values(['series','dt']).reset_index(drop=True)
c=df.censored.values==1; U=c&(df.rec_ok.values==0)
pu=pd.Series(U).groupby(df.series).shift(1).fillna(False).values.astype(bool)
print(os.environ.get('STOCK_MIN'),os.environ.get('STOCK_ABS'),'cens',round(c.mean(),3),'U',round(U.mean(),3),'U|prevU',round(U[pu].mean(),3),'dem on U',round(df.demand[U].mean(),2),'dem all',round(df.demand.mean(),2),flush=True)
