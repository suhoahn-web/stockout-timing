"""Review 2-2: restocking after the first stockout in the real data (2,000 analysis series, frn_sub + hourly stock status).
Defines per stockout day: restocked (an in-stock hour after the first stockout hour), previous-day stockout, the
manuscript's rho (profile share before the first stockout) and rho_all (profile share of ALL in-stock hours).
Reports how the opening-stockout class (rho<0.15, 'U') changes if rho_all is used. Output results/review/restock_*.csv"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys; sys.path.insert(0, _ROOT + "/code/frn")
import numpy as np, pandas as pd, frn_pilot as fp
O = _ROOT + "/results/review/"
df = pd.read_parquet(_ROOT + "/data/frn_sub.parquet"); st = pd.read_parquet(_ROOT + "/work/frn_sub_stock.parquet")
assert (st.series.values == df.series.values).all() and (st.dt.values == df.dt.values).all()
S = st[[f"s{h}" for h in range(16)]].values.astype(bool)   # True = out of stock in that hour
df = fp.recover(df)
hc = [f"h{h}" for h in range(16)]
tr0 = (df.dt < fp.SPLIT) & (df.censored == 0)
prof = df[tr0].groupby("series")[hc].sum(); prof = prof.div(prof.sum(1).replace(0, np.nan), axis=0).fillna(1 / 16)
P = prof.loc[df.series].values
cens = df.censored.values == 1; so = df.so_hour.values
rho = np.where(cens, np.concatenate([np.zeros((len(P), 1)), np.cumsum(P, 1)], 1)[np.arange(len(P)), np.clip(so, 0, 16)], 1.0)
rho_all = np.where(cens, (P * ~S).sum(1), 1.0)
after = np.arange(16)[None, :] > so[:, None]
restock = cens & ((~S) & after).any(1)
U = cens & (df.rec_ok.values == 0); late = cens & ~U
g = df.series.values
prev_c = pd.Series(cens).groupby(g).shift(1).fillna(False).values.astype(bool)
prev_end = pd.Series(S[:, 15]).groupby(g).shift(1).fillna(False).values.astype(bool)   # out of stock at the last hour of the previous day
lvl = pd.Series(np.where(cens, np.nan, df.sales.values)).groupby(g).transform(lambda x: x.shift(1).rolling(28, min_periods=5).mean()).values
ratio = df.sales.values / np.where(lvl > 0, lvl, np.nan)
hours_out = S.sum(1)
# sales after restock: sales in in-stock hours after the first stockout, relative to their profile share
H = df[hc].values
sales_after = np.where(after & ~S, H, 0).sum(1); share_after = np.where(after & ~S, P, 0).sum(1)
def summ(mask, name):
    return dict(group=name, days=int(mask.sum()), share_of_all_days=mask.mean(), share_of_stockout_days=mask.sum() / cens.sum(),
                restocked=restock[mask].mean(), prev_day_stockout=prev_c[mask].mean(), prev_day_out_at_close=prev_end[mask].mean(),
                sales_zero=(df.sales.values[mask] <= 0).mean(), median_sales_over_level=np.nanmedian(ratio[mask]),
                mean_sales_over_level=np.nanmean(np.clip(ratio[mask], 0, 10)), mean_hours_out=hours_out[mask].mean(),
                full_day_out=(hours_out[mask] == 16).mean(), rho_all_ge015=(rho_all[mask] >= 0.15).mean(),
                median_rho_all=np.median(rho_all[mask]))
rows = [summ(cens, "all stockout days"), summ(cens & (so == 0), "first stockout at 06h"), summ(U, "opening stockout U (rho<0.15)"),
        summ(late, "late stockout (rho>=0.15)"), summ(U & restock, "U and restocked"), summ(U & ~restock, "U not restocked")]
for part, m in [("train", (df.dt < fp.SPLIT).values), ("test", (df.dt >= fp.SPLIT).values)]:
    rows.append(summ(U & m, f"U, {part} period"))
r = pd.DataFrame(rows); r.to_csv(O + "restock_stats.csv", index=False)
pd.set_option("display.width", 250); print(r.round(3).T.to_string())
# reclassification under rho_all
Ua = cens & (rho_all < 0.15)
print("U share of all days: rho", U.mean().round(4), " rho_all", Ua.mean().round(4), " U->recoverable under rho_all", (U & ~Ua).sum(), "of", U.sum())
# restock timing among restocked 06h days: first in-stock hour after so
first_in = np.where(restock, np.argmax((~S) & after, 1), -1)
ft = pd.Series(first_in[restock & (so == 0)]).value_counts(normalize=True).sort_index()
print("first in-stock hour (0=06h) after 06h stockout, restocked days:\n", ft.round(3).to_string())
ft.to_csv(O + "restock_first_in_hour.csv")
# per-series share of U days that are restocked (training period), for split analyses
trm = (df.dt < fp.SPLIT).values
ser = pd.DataFrame(dict(series=g, U=U & trm, Ur=U & restock & trm, tr=trm)).groupby("series").sum()
ser["u_share"] = ser.U / ser.tr; ser["restock_share_of_U"] = ser.Ur / ser.U.replace(0, np.nan)
ser.to_csv(O + "restock_series.csv"); print(ser.describe().round(3).to_string())
# conditional probabilities for the semi-synthetic restock panel: P(06h-out & restocked | previous day out at close)
print("P(so==0 & restock | prev out at close)", (restock & (so == 0))[prev_end].mean().round(3), " | not prev out", (restock & (so == 0))[~prev_end].mean().round(4))
print("P(so==0 | prev out at close)", (cens & (so == 0))[prev_end].mean().round(3), "P(prev out at close)", prev_end.mean().round(3))
np.save(_ROOT + "/work/restock_first_in.npy", first_in[restock & (so == 0)])
