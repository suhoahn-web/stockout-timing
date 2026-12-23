"""Calibrated semi-synthetic panel (truth known) for Chronos-2: NB(r=3) demand around the real level, real intraday
shapes, legacy stocking rule WITH a minimum stock (0.5 x 90-day sales mean + 0.5), which matches the real stockout
statistics (censored ~0.43, unrecoverable ~0.057 of days). Usage:
  python gen_calib_semisyn.py <FreshRetailNet-LT train.parquet> <seed> <out.parquet>
Output columns: series, dt, demand, sales, censored, so_hour, recovered, rec_ok, U, y_rec, y_imp28, lvl28, y_impem, lvlem
(+ covariates). History variants as in build_real_panel.py (Gamma k=3 replaced by NB r=3 because demand is a count)."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
from scipy.stats import nbinom
SPLIT = pd.Timestamp("2025-04-15"); R = 3.0; SMIN, SABS = 0.5, 0.5
hc = [f"h{h}" for h in range(16)]

def make_sub(path):
    t = pq.read_table(path); d = {}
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
    for h in range(16): sub[hc[h]] = HS[:, h]
    sub['sales'] = sub.sale_amount
    return sub.sort_values(['series', 'dt']).reset_index(drop=True)

def recover(df):
    tr = (df.dt < SPLIT) & (df.censored == 0)
    prof = df[tr].groupby('series')[hc].sum(); prof = prof.div(prof.sum(axis=1).replace(0, np.nan), axis=0).fillna(1/16)
    P = prof.loc[df.series].values; cb = np.concatenate([np.zeros((len(P), 1)), np.cumsum(P, 1)], 1)
    share = cb[np.arange(len(P)), df.so_hour.clip(0, 16).values]
    rec = np.where(df.censored == 1, df.sales / np.where(share >= 0.15, share, np.nan), df.sales)
    rec = np.where(np.isfinite(rec), np.maximum(rec, df.sales), np.nan)
    cap = df[tr].groupby('series').sales.quantile(0.99).reindex(df.series).values * 5
    df['recovered'] = np.minimum(rec, np.where(np.isfinite(cap), cap, np.inf)); df['rec_ok'] = np.isfinite(df.recovered).astype(int)
    return df

def build(df, seed):
    rng = np.random.default_rng(seed); df = recover(df)
    P = pd.Series(np.where(df.censored == 1, df.recovered, df.sales), index=df.index)
    P = P.fillna(P.groupby(df.series).transform("median")).fillna(0)
    lvl = P.groupby(df.series).transform(lambda x: x.rolling(15, center=True, min_periods=1).mean())
    dow = df.dt.dt.dayofweek
    f = (P / lvl.replace(0, np.nan)).groupby([df.series, dow]).transform("mean").fillna(1).clip(0.3, 3)
    mu = np.maximum((lvl * f).values, 0.05)
    D = rng.negative_binomial(R, R / (R + mu)).astype(float)
    own = df[hc].values; tot = own.sum(1); okday = (df.censored.values == 0) & (tot > 0)
    shape = np.empty_like(own, dtype=float)
    for s, idx in df.groupby("series").indices.items():
        good = idx[okday[idx]]
        if len(good) == 0: shape[idx] = 1 / 16; continue
        pk = rng.choice(good, len(idx)); shape[idx] = own[pk] / tot[pk][:, None]
    out = df[["series", "dt"] + [c for c in df.columns if c not in hc + ["series", "dt", "recovered", "rec_ok"]]].copy()
    out["demand"] = D
    sales = np.zeros(len(out)); stock = np.zeros(len(out))
    saf = dict(zip(out.series.unique(), rng.uniform(0, 1.2, out.series.nunique())))
    for s, idx in out.groupby("series").indices.items():
        d = D[idx]; sl = np.zeros(len(idx)); st = np.zeros(len(idx))
        for i in range(len(idx)):
            base = sl[max(0, i - 28):i].mean() if i >= 7 else d[:7].mean()
            st[i] = max(np.round(base * (1 + saf[s]), 1), SMIN * (sl[max(0, i - 90):i].mean() if i >= 7 else d[:7].mean()) + SABS)
            sl[i] = min(d[i], st[i])
        sales[idx] = sl; stock[idx] = st
    cens = (D > stock + 1e-9).astype(int); cum = np.cumsum(shape * D[:, None], 1)
    so = np.where(cens == 1, (cum >= stock[:, None] - 1e-9).argmax(1), 16)
    hourly = np.diff(np.concatenate([np.zeros((len(out), 1)), np.minimum(cum, stock[:, None])], 1), axis=1)
    for j, c in enumerate(hc): out[c] = hourly[:, j]
    out["sales"] = sales; out["censored"] = cens; out["so_hour"] = so
    return recover(out)

def variants(df):
    U = (df.censored.values == 1) & (df.rec_ok.values == 0); df['U'] = U.astype(int)
    g = df.series.values; s = df.sales.values
    base = np.where(U, np.nan, df.recovered.fillna(df.sales).values)
    def level(x):
        lv = pd.Series(x).groupby(g).transform(lambda v: v.shift(1).rolling(28, min_periods=3).mean())
        return np.maximum(lv.fillna(pd.Series(x).groupby(g).transform('mean')).fillna(0.5).values, 0.05)
    def cmean(mu):
        p = R / (R + mu); sf = np.floor(s).astype(int); part = np.zeros_like(mu)
        for k in range(int(sf.max()) + 1): part += np.where(k <= sf, k * nbinom.pmf(k, R, p), 0.0)
        tail = np.maximum(1 - nbinom.cdf(sf, R, p), 1e-12)
        return np.maximum((mu - part) / tail, sf + 1)
    m28 = level(base); mem = m28.copy()
    for it in range(20):
        mn = level(np.where(U, cmean(mem), base)); dd = np.max(np.abs(mn - mem)); mem = mn
        if dd < 1e-3: break
    df['y_naive'] = s; df['y_rec'] = df.recovered.fillna(df.sales).values
    df['y_imp28'] = np.where(U, cmean(m28), df.y_rec); df['y_impem'] = np.where(U, cmean(mem), df.y_rec)
    df['lvl28'] = m28; df['lvlem'] = mem
    return df, U, it

if __name__ == "__main__":
    src = sys.argv[1]; seed = int(sys.argv[2])
    sub = pd.read_parquet(src) if src.endswith("frn_sub.parquet") else make_sub(src)
    df, U, it = variants(build(sub, seed))
    keep = ['series', 'dt', 'demand', 'sales', 'censored', 'so_hour', 'rec_ok', 'U', 'recovered', 'y_naive', 'y_rec', 'y_imp28',
            'y_impem', 'lvl28', 'lvlem', 'discount', 'activity_flag', 'holiday_flag', 'avg_temperature', 'precpt']
    df[keep].to_parquet(sys.argv[3])
    print('rows', len(df), 'censored', round(df.censored.mean(), 4), 'U', round(U.mean(), 4), 'true D on U', round(df.demand[U].mean(), 2),
          'fill28 on U', round(df.y_imp28[U].mean(), 3), 'fillem on U', round(df.y_impem[U].mean(), 3), 'EM iters', it + 1)
