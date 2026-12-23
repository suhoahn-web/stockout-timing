"""Real FreshRetailNet-LT panel (2,000 series): LightGBM quantile forecasts for the per-series analysis by
stockout frequency and for the over-forecast decomposition.  Same features/settings as real_unrec_fc.py.
Methods: M1 (sales history + sales targets), U0 (= M3a: intraday recovery, unrecoverable days dropped from targets),
U2_28 (recommended: recovery + conditional imputation E[D|D>s], Gamma k=3 around trailing-28 level; 5 draws).
Output: <out>.q.parquet  one row per test day: series, dt, sales, censored, so_hour, rec_ok, U, recovered, lvl28,
        fill28, and q_<method>_<tau>;  <out>.train_stats.parquet: per-series training-period stockout statistics."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os, time
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.special import gammaincc
from scipy.stats import gamma as G
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp
out = sys.argv[1]
TAUS = [float(x) for x in os.environ.get("TAUS", "0.9,0.8,0.95").split(",")]
METHODS = os.environ.get("METHODS", "M1,U0,U2_28").split(",")
K = 3.0; t0 = time.time()
df = fp.recover(pd.read_parquet(_ROOT + "/data/frn_sub.parquet")).sort_values(["series", "dt"]).reset_index(drop=True)
cens = df.censored.values == 1; ok = df.rec_ok.values == 1; U = cens & ~ok
g = df.series.values; s = df.sales.values
base = np.where(U, np.nan, df.recovered.fillna(df.sales).values)
lv = pd.Series(base).groupby(g).transform(lambda v: v.shift(1).rolling(28, min_periods=3).mean())
m28 = np.maximum(lv.fillna(pd.Series(base).groupby(g).transform("mean")).fillna(0.5).values, 0.05)
th = m28 / K
fill = np.maximum(m28 * gammaincc(K + 1, s / th) / np.maximum(gammaincc(K, s / th), 1e-12), s)
start = df.dt.min() + pd.Timedelta(days=28)
tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values; te = (df.dt >= fp.SPLIT).values
pre = (df.dt < fp.SPLIT).values
st = pd.DataFrame(dict(series=g[pre], cens=cens[pre], U=U[pre], late=(cens & ok & (df.so_hour.values >= 12))[pre],
                       early_rec=(cens & ok & (df.so_hour.values < 12))[pre], sales=s[pre]))
st = st.groupby("series").agg(cens_rate=("cens", "mean"), U_share=("U", "mean"), late_share=("late", "mean"),
                              early_rec_share=("early_rec", "mean"), mean_sales=("sales", "mean"), n_train=("sales", "size"))
st.to_parquet(out + ".train_stats.parquet")

def fit_w(X_tr, y_tr, w_tr, X_te, tau):
    a = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    b = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / a; init = np.quantile(yn, tau)
    prm = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
               feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    bst = lgb.train(prm, lgb.Dataset(X_tr, yn, weight=w_tr, init_score=np.full(len(yn), init)), num_boost_round=400)
    return np.maximum((bst.predict(X_te) + init) * b, 0)

QS = df.loc[te, ["series", "dt", "sales", "censored", "so_hour", "rec_ok", "recovered"]].reset_index(drop=True)
QS["U"] = U[te]; QS["lvl28"] = m28[te]; QS["fill28"] = fill[te]
keep = tr & (~cens | ok); ik = np.where(keep)[0]; iu = np.where(tr & U)[0]; itr = np.where(tr)[0]
for meth in METHODS:
    if meth == "M1":
        F = fp.make_features(df, "sales"); Xtr, ytr, wtr = F.iloc[itr], s[itr], np.ones(len(itr))
    elif meth == "U0":
        df["hist"] = df.recovered.fillna(df.sales); F = fp.make_features(df, "hist")
        Xtr, ytr, wtr = F.iloc[ik], df.recovered.values[ik], np.ones(len(ik))
    else:
        df["hist"] = np.where(U, fill, df.recovered.fillna(df.sales)); F = fp.make_features(df, "hist")
        rng = np.random.default_rng(7); Fs = G.cdf(s, K, scale=th)
        Xs, ys, ws = [F.iloc[ik]], [df.recovered.values[ik]], [np.ones(len(ik))]
        for k in range(5):
            u = Fs + rng.uniform(size=len(s)) * (1 - Fs)
            dr = np.maximum(G.ppf(np.minimum(u, 1 - 1e-9), K, scale=th), s)
            Xs.append(F.iloc[iu]); ys.append(dr[iu]); ws.append(np.full(len(iu), 0.2))
        Xtr, ytr, wtr = pd.concat(Xs), np.concatenate(ys), np.concatenate(ws)
    for tau in TAUS:
        QS[f"q_{meth}_{tau}"] = fit_w(Xtr, ytr, wtr, F[te], tau)
        QS.to_parquet(out + ".q.parquet")
        c0 = QS.censored.values == 0
        print(meth, tau, "csl_unc", round(float((QS.sales.values[c0] <= QS[f"q_{meth}_{tau}"].values[c0]).mean()), 4),
              f"{time.time()-t0:.0f}s", flush=True)
print("done", f"{time.time()-t0:.0f}s", flush=True)
