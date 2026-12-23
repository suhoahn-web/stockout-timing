"""Forecast-level comparison on REAL FreshRetailNet data of ways to treat unrecoverable stockout days.
Real truth is unknown on censored days, so we report cost on three kinds of test day, each with its own bias:
  unc   : uncensored test days, truth = sales (low-demand days; favours LOW forecasts)
  late  : recoverable stockouts after 18:00 (so_hour >= 12), truth ~ recovered demand (favours HIGH forecasts)
  lb    : all censored test days, Powell lower bound tau*max(sales - q, 0) (ignores over-stock cost)
Methods (LightGBM quantile, same features/settings as the semi-synthetic runs):
  U0  : M3a  -- unrec days dropped from targets, history uses their sales
  U2_28 / U2_exp : conditional imputation E[D | D > sales], Gamma(k=3) around trailing-28 / expanding level
  U2_em28 / U2_emexp : same, level re-estimated by EM
Imputed days: history input = conditional mean; targets = 5 truncated-Gamma draws (weight 0.2 each)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.special import gammaincc
from scipy.stats import gamma as G
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp

out = sys.argv[1]
TAUS = [float(x) for x in os.environ.get("TAUS", "0.9").split(",")]
METHODS = os.environ.get("METHODS", "U0,U2_28,U2_exp,U2_em28,U2_emexp").split(",")
K = 3.0
df = fp.recover(pd.read_parquet(_ROOT + "/data/frn_sub.parquet")).sort_values(["series", "dt"]).reset_index(drop=True)
cens = df.censored.values == 1; U = cens & (df.rec_ok.values == 0)
g = df.series.values; s = df.sales.values
base = np.where(U, np.nan, df.recovered.fillna(df.sales).values)

def level(x, kind):
    z = pd.Series(x).groupby(g)
    lv = z.transform(lambda v: v.shift(1).expanding(min_periods=3).mean()) if kind == "exp" else \
        z.transform(lambda v: v.shift(1).rolling(28, min_periods=3).mean())
    return np.maximum(lv.fillna(pd.Series(x).groupby(g).transform("mean")).fillna(0.5).values, 0.05)

def cmean(m):
    th = m / K
    return np.maximum(m * gammaincc(K + 1, s / th) / np.maximum(gammaincc(K, s / th), 1e-12), s)

def anchor(kind, em):
    m = level(base, kind)
    if em:
        for it in range(20):
            filled = np.where(U, cmean(m), base); m2 = level(filled, kind)
            d = np.max(np.abs(m2 - m)); m = m2
            if d < 1e-3:
                break
        print(f"EM {kind}: {it+1} iters, last change {d:.4f}", flush=True)
    return m

start = df.dt.min() + pd.Timedelta(days=28)
tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values
te = (df.dt >= fp.SPLIT).values
ok = df.rec_ok.values == 1
s_te = s[te]; c_te = cens[te]; U_te = U[te]
late_te = (c_te & ok[te] & (df.so_hour.values[te] >= 12))
rec_te = df.recovered.values[te]

def fit_w(X_tr, y_tr, w_tr, X_te, tau):
    a = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    b = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / a; init = np.quantile(yn, tau)
    prm = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
               feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    bst = lgb.train(prm, lgb.Dataset(X_tr, yn, weight=w_tr, init_score=np.full(len(yn), init)), num_boost_round=400)
    return np.maximum((bst.predict(X_te) + init) * b, 0)

rows = []; QS = {"series": g[te], "unc": ~c_te, "late": late_te, "U": U_te}
keep = tr & (~cens | ok); ik = np.where(keep)[0]; iu = np.where(tr & U)[0]
for meth in METHODS:
    if meth == "U0":
        df["hist"] = df.recovered.fillna(df.sales)
        F = fp.make_features(df, "hist")
        Xs, ys, ws = [F.iloc[ik]], [df.recovered.values[ik]], [np.ones(len(ik))]
    else:
        kind = "exp" if meth.endswith("exp") else "28"
        m = anchor(kind, "em" in meth)
        fill = cmean(m)
        print(meth, "mean fill on U", round(float(fill[U].mean()), 3), "mean level on U", round(float(m[U].mean()), 3), flush=True)
        df["hist"] = np.where(U, fill, df.recovered.fillna(df.sales))
        F = fp.make_features(df, "hist")
        rng = np.random.default_rng(7); th = m / K; Fs = G.cdf(s, K, scale=th)
        Xs, ys, ws = [F.iloc[ik]], [df.recovered.values[ik]], [np.ones(len(ik))]
        for k in range(5):
            u = Fs + rng.uniform(size=len(s)) * (1 - Fs)
            dr = np.maximum(G.ppf(np.minimum(u, 1 - 1e-9), K, scale=th), s)
            Xs.append(F.iloc[iu]); ys.append(dr[iu]); ws.append(np.full(len(iu), 0.2))
    Xtr = pd.concat(Xs); ytr = np.concatenate(ys); wtr = np.concatenate(ws)
    for tau in TAUS:
        q = fit_w(Xtr, ytr, wtr, F[te], tau)
        pin = lambda y, qq: tau * np.maximum(y - qq, 0) + (1 - tau) * np.maximum(qq - y, 0)
        cu = pin(s_te, q); cl = pin(rec_te, q); lb = tau * np.maximum(s_te - q, 0)
        rows.append(dict(tau=tau, method=meth, cost_unc=cu[~c_te].mean(), csl_unc=(s_te[~c_te] <= q[~c_te]).mean(),
                         cost_late=cl[late_te].mean(), csl_late=(rec_te[late_te] <= q[late_te]).mean(),
                         lb_cens=lb[c_te].mean(), q_all=q.mean(), q_U=q[U_te].mean(), q_unc=q[~c_te].mean()))
        QS[f"{meth}_{tau}"] = q
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False); pd.DataFrame(QS).to_parquet(out + ".q.parquet")
