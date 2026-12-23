"""Build the REAL FreshRetailNet-LT panel (same 2,000 series as the container subset) with history variants
for Chronos-2.  Usage: python build_real_panel.py <LT parquet with hours_sale/hours_stock_status> <out.parquet>
Columns out: series, dt, sales, censored, so_hour, rec_ok, U (unrecoverable stockout day), recovered,
  y_naive  = sales
  y_rec    = recovered on recoverable stockout days, sales elsewhere (M3a; U days keep sales ~0)
  y_imp28  = y_rec but U days = E[D | D > sales], Gamma(k=3) around trailing-28-day level (recommended)
  y_impem  = same with level re-estimated by EM (28-day window, 20 iters)
  lvl28, lvlem = the Gamma means used (for FT draws: D ~ Gamma(3, lvl/3) truncated to D > sales)
Also prints a check line; container reference: n=1,510,660 rows, censored 0.4713, U 0.0629."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
from scipy.special import gammaincc
SPLIT = pd.Timestamp("2025-04-15"); K = 3.0
t = pq.read_table(sys.argv[1]); d = {}
for c in t.column_names:
    col = t.column(c)
    d[c] = pc.list_flatten(col).to_numpy(zero_copy_only=False).reshape(len(col), -1) if str(col.type).startswith('list') else col.to_numpy()
hs, st = d.pop('hours_sale'), d.pop('hours_stock_status')
df = pd.DataFrame(d); df['dt'] = pd.to_datetime(df.dt)
df['series'] = df.store_id.astype(np.int64) * 100000 + df.product_id
n = df.groupby('series').size(); long_ids = n[n >= 700].index
pick = np.random.default_rng(0).choice(long_ids, size=min(2000, len(long_ids)), replace=False)
m = df.series.isin(pick).values; sub = df[m].copy(); S = st[m][:, 6:22]; HS = hs[m][:, 6:22]
sub['censored'] = (S.sum(1) > 0).astype(int); sub['so_hour'] = np.where(S.sum(1) > 0, S.argmax(1), 16)
hcols = [f'h{h}' for h in range(16)]
for h in range(16): sub[hcols[h]] = HS[:, h]
sub['sales'] = sub.sale_amount
df = sub.sort_values(['series', 'dt']).reset_index(drop=True)
# intraday-profile recovery (Lau & Lau type), identical to container frn_pilot.recover
tr = (df.dt < SPLIT) & (df.censored == 0)
prof = df[tr].groupby('series')[hcols].sum(); prof = prof.div(prof.sum(1).replace(0, np.nan), axis=0).fillna(1/16)
P = prof.loc[df.series].values; cb = np.concatenate([np.zeros((len(P), 1)), np.cumsum(P, 1)], 1)
share = cb[np.arange(len(P)), df.so_hour.clip(0, 16).values]
rec = np.where(df.censored == 1, df.sales / np.where(share >= 0.15, share, np.nan), df.sales)
rec = np.where(np.isfinite(rec), np.maximum(rec, df.sales), np.nan)
cap = df[tr].groupby('series').sales.quantile(0.99).reindex(df.series).values * 5
df['recovered'] = np.minimum(rec, np.where(np.isfinite(cap), cap, np.inf)); df['rec_ok'] = np.isfinite(df.recovered).astype(int)
U = (df.censored.values == 1) & (df.rec_ok.values == 0); df['U'] = U.astype(int)
g = df.series.values; s = df.sales.values
base = np.where(U, np.nan, df.recovered.fillna(df.sales).values)
def level(x):
    lv = pd.Series(x).groupby(g).transform(lambda v: v.shift(1).rolling(28, min_periods=3).mean())
    return np.maximum(lv.fillna(pd.Series(x).groupby(g).transform('mean')).fillna(0.5).values, 0.05)
def cmean(mu):
    th = mu / K
    return np.maximum(mu * gammaincc(K + 1, s / th) / np.maximum(gammaincc(K, s / th), 1e-12), s)
m28 = level(base); mem = m28.copy()
for it in range(20):
    mn = level(np.where(U, cmean(mem), base)); dd = np.max(np.abs(mn - mem)); mem = mn
    if dd < 1e-3: break
df['y_naive'] = s; df['y_rec'] = df.recovered.fillna(df.sales).values
df['y_imp28'] = np.where(U, cmean(m28), df.y_rec); df['y_impem'] = np.where(U, cmean(mem), df.y_rec)
df['lvl28'] = m28; df['lvlem'] = mem
keep = ['series', 'dt', 'sales', 'censored', 'so_hour', 'rec_ok', 'U', 'recovered', 'y_naive', 'y_rec', 'y_imp28', 'y_impem',
        'lvl28', 'lvlem', 'third_category_id', 'city_id', 'store_id', 'discount', 'activity_flag', 'holiday_flag', 'avg_temperature', 'precpt']
df[keep].to_parquet(sys.argv[2])
print('rows', len(df), 'series', df.series.nunique(), 'censored', round(df.censored.mean(), 4), 'U', round(U.mean(), 4),
      'fill28 on U', round(df.y_imp28[U].mean(), 3), 'fillem on U', round(df.y_impem[U].mean(), 3), 'EM iters', it + 1)
