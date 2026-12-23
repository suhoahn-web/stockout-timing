"""Prepare a daily panel subsample of FreshRetailNet-LT for the pilot."""
import sys, numpy as np, pandas as pd
from frn_load import load
d = load(sys.argv[1])
hs, st = d.pop('hours_sale'), d.pop('hours_stock_status')
df = pd.DataFrame(d)
df['dt'] = pd.to_datetime(df.dt)
df['series'] = df.store_id.astype(np.int64) * 100000 + df.product_id
n = df.groupby('series').size()
rate = df.assign(c=(df.stock_hour6_22_cnt > 0)).groupby('series').c.mean()
long_ids = n[n >= 700].index
print("series with >=700 days:", len(long_ids))
print("their censored-rate quartiles:", rate[long_ids].quantile([.1,.25,.5,.75,.9]).round(3).to_dict())
print("series with >=700 days and rate<=0.2:", (rate[long_ids] <= 0.2).sum())
rng = np.random.default_rng(0)
pick = rng.choice(long_ids, size=min(2000, len(long_ids)), replace=False)
m = df.series.isin(pick).values
sub = df[m].copy()
S = st[m][:, 6:22]; HS = hs[m][:, 6:22]
sub['censored'] = (S.sum(1) > 0).astype(int)
sub['full_out'] = (S.sum(1) == 16).astype(int)
first = np.where(S.sum(1) > 0, S.argmax(1), 16)
sub['so_hour'] = first
# store hourly arrays as separate columns for profile estimation
for h in range(16):
    sub[f'h{h}'] = HS[:, h]
sub['sales'] = sub.sale_amount
sub = sub.sort_values(['series', 'dt']).reset_index(drop=True)
sub.to_parquet(sys.argv[2])
print(sub.shape, sub.dt.min(), sub.dt.max(), "censored share", sub.censored.mean(), "full-out share", sub.full_out.mean())
