"""EDA on FreshRetailNet-LT: check stock flag direction and censoring structure."""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1]
df = pd.read_parquet(path)
print(df.shape)
print(df.dtypes)
print(df.head(3).T)

hs = np.stack(df["hours_sale"].values)          # (n, 24)
st = np.stack(df["hours_stock_status"].values)  # (n, 24)
print("stock status values:", np.unique(st, return_counts=True))
# direction check: sales in hours flagged 1 vs 0 (during 6-22)
win = slice(6, 22)
s1 = hs[:, win][st[:, win] == 1]
s0 = hs[:, win][st[:, win] == 0]
print("mean hourly sale when flag=1: %.4f  (share>0 %.3f)" % (s1.mean(), (s1 > 0).mean()))
print("mean hourly sale when flag=0: %.4f  (share>0 %.3f)" % (s0.mean(), (s0 > 0).mean()))
# compare with stock_hour6_22_cnt
cnt1 = (st[:, win] == 1).sum(1)
print("corr(stock_hour6_22_cnt, #flag1 in 6-22):", np.corrcoef(df.stock_hour6_22_cnt, cnt1)[0, 1])
print("stock_hour6_22_cnt describe:\n", df.stock_hour6_22_cnt.describe())
df["censored"] = (df.stock_hour6_22_cnt > 0).astype(int)
print("share of censored days:", df.censored.mean())
key = ["store_id", "product_id"]
rate = df.groupby(key).censored.mean()
print("per-series stockout-day rate:\n", rate.describe(percentiles=[.1, .25, .5, .75, .9]))
n_days = df.groupby(key).size()
print("days per series:\n", n_days.describe())
print("date range:", df.dt.min(), df.dt.max())
print("n series:", len(rate))
print("discount share<1:", (df.discount < 1).mean())
# daily sales vs censoring
print(df.groupby("censored").sale_amount.describe())
