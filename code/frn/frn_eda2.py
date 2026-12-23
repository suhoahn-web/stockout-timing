import sys, numpy as np, pandas as pd
from frn_load import load
d = load(sys.argv[1])
hs, st = d.pop('hours_sale'), d.pop('hours_stock_status')
df = pd.DataFrame(d)
print(df.shape, hs.shape, st.shape)
print("stock status values:", np.unique(st, return_counts=True))
win = slice(6, 22)
a, b = hs[:, win], st[:, win]
for v in [0, 1]:
    x = a[b == v]; print(f"flag={v}: mean hourly sale {x.mean():.4f}, share>0 {(x>0).mean():.3f}, n={x.size}")
cnt1 = (b == 1).sum(1); cnt0 = (b == 0).sum(1)
print("corr(cnt, #flag1)", np.corrcoef(df.stock_hour6_22_cnt, cnt1)[0,1], " corr(cnt,#flag0)", np.corrcoef(df.stock_hour6_22_cnt, cnt0)[0,1])
print(df.stock_hour6_22_cnt.describe())
df['censored'] = (df.stock_hour6_22_cnt > 0).astype(int)
print("censored day share", df.censored.mean())
key = ['store_id', 'product_id']
r = df.groupby(key).censored.mean()
print("per-series censored rate\n", r.describe(percentiles=[.1,.25,.5,.75,.9]))
print("days per series\n", df.groupby(key).size().describe())
print("dates", df.dt.min(), df.dt.max(), "n series", len(r))
print("discount<1 share", (df.discount < 1).mean(), "activity share", df.activity_flag.mean())
print(df.groupby('censored').sale_amount.describe())
print("hourly sale sum vs sale_amount corr", np.corrcoef(hs.sum(1), df.sale_amount)[0,1], "ratio", (hs.sum(1)/np.maximum(df.sale_amount,1e-9))[df.sale_amount>0].mean())
