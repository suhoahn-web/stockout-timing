"""Validate intraday-profile recovery on REAL uncensored days by pseudo-censoring.
For each uncensored test day with sales>0, pick a random cutoff hour c (stockout at hour index c,
i.e. 6+c o'clock), hide hours >= c, recover total = observed / profile share before c.
Compare recovered vs actual daily sales (true demand on uncensored days)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, _ROOT + "/code/frn")
from frn_pilot import SPLIT

df = pd.read_parquet(sys.argv[1])
hcols = [f"h{h}" for h in range(16)]
tr = (df.dt < SPLIT) & (df.censored == 0)
prof = df[tr].groupby("series")[hcols].sum()
prof = prof.div(prof.sum(1).replace(0, np.nan), axis=0).fillna(1 / 16)
# day-of-week specific profile as a variant
df["dow"] = df.dt.dt.dayofweek
te = df[(df.dt >= SPLIT) & (df.censored == 0) & (df.sales > 0)].copy()
rng = np.random.default_rng(0)
c = rng.integers(2, 15, len(te))  # stockout between 8:00 and 20:00
H = te[hcols].values
obs = np.where(np.arange(16)[None, :] < c[:, None], H, 0).sum(1)
P = prof.loc[te.series].values
share = np.concatenate([np.zeros((len(P), 1)), np.cumsum(P, 1)], 1)[np.arange(len(P)), c]
ok = share >= 0.15
rec = np.where(ok, obs / np.where(ok, share, 1), np.nan)
rec = np.maximum(rec, obs)
act = te.sales.values
out = pd.DataFrame(dict(c=c + 6, act=act, obs=obs, rec=rec, ok=ok))
out = out[out.ok]
out["ape_rec"] = (out.rec - out.act).abs() / out.act
out["ape_obs"] = (out.obs - out.act).abs() / out.act
out["ratio_rec"] = out.rec / out.act
print("n days:", len(out), "share recoverable:", ok.mean().round(3))
print("overall: MdAPE rec %.3f vs sales-as-demand %.3f; total ratio rec/act %.3f, obs/act %.3f" % (
    out.ape_rec.median(), out.ape_obs.median(), out.rec.sum() / out.act.sum(), out.obs.sum() / out.act.sum()))
out["cb"] = pd.cut(out.c, [7, 11, 15, 18, 21], labels=["8-11h", "12-15h", "16-18h", "19-20h"])
g = out.groupby("cb", observed=True)
print(pd.DataFrame(dict(n=g.size(), MdAPE_rec=g.ape_rec.median(), MdAPE_obs=g.ape_obs.median(),
                        ratio_rec=g.rec.sum() / g.act.sum(), ratio_obs=g.obs.sum() / g.act.sum(),
                        p10_ratio=g.ratio_rec.quantile(0.1), p90_ratio=g.ratio_rec.quantile(0.9))).round(3))
out.to_csv(sys.argv[2], index=False)
