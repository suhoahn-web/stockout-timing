"""Calibrated semi-synthetic panel (truth known; STOCK_MIN=STOCK_ABS=0.5 -> censored ~0.43, unrecoverable ~0.057,
same generator as main_table.py PANEL=calib) for (i) the per-series analysis by stockout frequency with TRUE cost and
(ii) validating the real-data over-forecast decomposition (the real-data coverage estimator is applied here and
compared with the true coverage).  Methods ORA (trained on true demand), M1, U0, U2 (NB r=3 conditional
imputation around trailing-28 level, 5 draws), same as main_table.py.
Output: <out>.q.parquet per test day: series, dt, demand, sales, censored, so_hour, rec_ok, U, recovered, lvl28,
        q_<method>_<tau>; <out>.train_stats.parquet."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os, time
os.environ["STOCK_MIN"] = "0.5"; os.environ["STOCK_ABS"] = "0.5"
sys.path.insert(0, _ROOT + "/code/frn")
import numpy as np, pandas as pd
from scipy.stats import nbinom
import frn_pilot as fp
from frn_semisyn_nb import build
seed = int(sys.argv[1]); out = sys.argv[2]
TAUS = [float(x) for x in os.environ.get("TAUS", "0.9,0.8,0.95").split(",")]
t0 = time.time(); R = 3.0
df = fp.recover(build(pd.read_parquet(_ROOT + "/data/frn_sub.parquet"), seed)).sort_values(["series", "dt"]).reset_index(drop=True)
cens = df.censored.values == 1; ok = df.rec_ok.values == 1; U = cens & ~ok; s = df.sales.values; g = df.series.values
print("rows", len(df), "censored", cens.mean().round(4), "unrec", U.mean().round(4), f"{time.time()-t0:.0f}s", flush=True)
df["rec_nan"] = np.where(U, np.nan, df.recovered.fillna(df.sales))
def cond_mean(m):
    p = R / (R + m); sf = np.floor(s).astype(int); part = np.zeros_like(m)
    for k in range(int(sf.max()) + 1):
        part += np.where(k <= sf, k * nbinom.pmf(k, R, p), 0.0)
    tail = np.maximum(1 - nbinom.cdf(sf, R, p), 1e-12)
    return np.maximum((m - part) / tail, sf + 1)
ser = pd.Series(df.rec_nan.values).groupby(g)
m28 = ser.transform(lambda z: z.shift(1).rolling(28, min_periods=3).mean())
m28 = np.maximum(m28.fillna(pd.Series(df.rec_nan.values).groupby(g).transform("mean")).fillna(0.5).values, 0.05)
p28 = R / (R + m28); Fs = nbinom.cdf(np.floor(s), R, p28); rng = np.random.default_rng(100 + seed)
def draw():
    u = Fs + rng.uniform(size=len(s)) * (1 - Fs)
    return np.maximum(nbinom.ppf(np.minimum(u, 1 - 1e-12), R, p28), np.floor(s) + 1)
EU = np.mean([draw() for _ in range(20)], axis=0)
base = df.recovered.fillna(df.sales).values.astype(float)
df["rec_imp"] = np.where(U, EU, base)
start = df.dt.min() + pd.Timedelta(days=28)
tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values; te = (df.dt >= fp.SPLIT).values; pre = (df.dt < fp.SPLIT).values
st = pd.DataFrame(dict(series=g[pre], cens=cens[pre], U=U[pre], late=(cens & ok & (df.so_hour.values >= 12))[pre], d=df.demand.values[pre]))
st.groupby("series").agg(cens_rate=("cens", "mean"), U_share=("U", "mean"), late_share=("late", "mean"),
                         mean_demand=("d", "mean")).to_parquet(out + ".train_stats.parquet")
F = {v: fp.make_features(df, v) for v in ["demand", "sales", "recovered", "rec_imp"]}
recv = df.recovered.values; keep = tr & (~cens | ok); ik = np.where(keep)[0]; iu = np.where(tr & U)[0]
QS = df.loc[te, ["series", "dt", "demand", "sales", "censored", "so_hour", "rec_ok", "recovered"]].reset_index(drop=True)
QS["U"] = U[te]; QS["lvl28"] = m28[te]
import lightgbm as lgb
def fit_w(X_tr, y_tr, w_tr, X_te, tau):
    a = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    b = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / a; init = np.quantile(yn, tau)
    prm = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
               feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    bst = lgb.train(prm, lgb.Dataset(X_tr, yn, weight=w_tr, init_score=np.full(len(yn), init)), num_boost_round=400)
    return np.maximum((bst.predict(X_te) + init) * b, 0)
Xs = [F["rec_imp"].iloc[ik]]; ys = [recv[ik]]; ws = [np.ones(len(ik))]
for k in range(5):
    Xs.append(F["rec_imp"].iloc[iu]); ys.append(draw()[iu]); ws.append(np.full(len(iu), 0.2))
XU2, yU2, wU2 = pd.concat(Xs), np.concatenate(ys), np.concatenate(ws)
d_te = df.demand.values[te]
for tau in TAUS:
    for name in ["ORA", "M1", "U0", "U2"]:
        if name == "ORA": q = fp.fit_predict(F["demand"][tr], df.demand.values[tr], F["demand"][te], tau)
        elif name == "M1": q = fp.fit_predict(F["sales"][tr], s[tr], F["sales"][te], tau)
        elif name == "U0": q = fp.fit_predict(F["recovered"][keep], recv[keep], F["recovered"][te], tau)
        else: q = fit_w(XU2, yU2, wU2, F["rec_imp"][te], tau)
        QS[f"q_{name}_{tau}"] = q; QS.to_parquet(out + ".q.parquet")
        print(name, tau, "true csl", round(float((d_te <= q).mean()), 4), "cost",
              round(float((tau * np.maximum(d_te - q, 0) + (1 - tau) * np.maximum(q - d_te, 0)).mean()), 4), f"{time.time()-t0:.0f}s", flush=True)
print("done", flush=True)
