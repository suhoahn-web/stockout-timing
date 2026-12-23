"""Real-data pilot on FreshRetailNet-LT subsample (2,000 long series).

Methods (global LightGBM quantile, 1-day ahead):
  M1  naive     : pinball on sales
  M2  drop      : drop censored days from training targets
  M3a recover   : series-specific intraday profile recovery (Lau & Lau type)
  M4  censored  : censored pinball loss on sales
Evaluation on test window (true demand unknown on censored days):
  E_unc  : pinball vs sales on uncensored test days (biased to low-demand days)
  E_lb   : Powell lower-bound loss on censored test days (lower bound of true cost)
  E_tot  : E_unc + E_lb averaged over all test days (lower bound of true cost)
"""
import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb

TAUS = [0.9, 0.8, 0.95]
SPLIT = pd.Timestamp("2025-04-15")


def recover(df):
    hcols = [f"h{h}" for h in range(16)]
    tr = (df.dt < SPLIT) & (df.censored == 0)
    prof = df[tr].groupby("series")[hcols].sum()
    prof = prof.div(prof.sum(1).replace(0, np.nan), axis=0).fillna(1 / 16)
    P = prof.loc[df.series].values
    cum_before = np.concatenate([np.zeros((len(P), 1)), np.cumsum(P, 1)], 1)  # share of hours < h
    h = df.so_hour.clip(0, 16).values
    share = cum_before[np.arange(len(P)), h]
    rec = np.where(df.censored == 1, df.sales / np.where(share >= 0.15, share, np.nan), df.sales)
    rec = np.where(np.isfinite(rec), np.maximum(rec, df.sales), np.nan)
    # cap extreme recoveries at 5x the series' uncensored 99th pct
    cap = df[tr].groupby("series").sales.quantile(0.99).reindex(df.series).values * 5
    df["recovered"] = np.minimum(rec, np.where(np.isfinite(cap), cap, np.inf))
    df["rec_ok"] = np.isfinite(df.recovered).astype(int)
    return df


def make_features(df, src):
    s = df[src].copy()
    if src == "recovered":
        s = s.fillna(df.sales)  # unrecoverable days fall back to sales as input
    g = s.groupby(df.series)
    X = pd.DataFrame(index=df.index)
    for L in [1, 2, 3, 4, 5, 6, 7, 14]:
        X[f"lag{L}"] = g.shift(L)
    sh = g.shift(1)
    X["rm7"] = sh.groupby(df.series).transform(lambda x: x.rolling(7, min_periods=3).mean())
    X["rm28"] = sh.groupby(df.series).transform(lambda x: x.rolling(28, min_periods=7).mean())
    X["rs28"] = sh.groupby(df.series).transform(lambda x: x.rolling(28, min_periods=7).std())
    cg = df.groupby("series").censored
    X["cens_lag1"] = cg.shift(1)
    X["cens_lag7"] = cg.shift(7)
    X["cens_rate28"] = cg.shift(1).groupby(df.series).transform(lambda x: x.rolling(28, min_periods=7).mean())
    X["so_hour_lag1"] = df.groupby("series").so_hour.shift(1)
    X["dow"] = df.dt.dt.dayofweek
    X["disc"] = 1 - df.discount
    X["activity"] = df.activity_flag
    X["holiday"] = df.holiday_flag
    X["temp"] = df.avg_temperature
    X["precpt"] = df.precpt
    X["cat3"] = df.third_category_id.astype("category")
    X["city"] = df.city_id.astype("category")
    return X


def cens_obj(tau, y, c):
    def obj(preds, data):
        under = preds < y
        g = np.where(under, -tau, 1 - tau)
        g = np.where((c == 1) & ~under, 0.0, g)
        return g, np.ones_like(preds)
    return obj


def fit_predict(X_tr, y_tr, X_te, tau, cens=None, custom=False):
    s_tr = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    s_te = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / s_tr
    init = np.quantile(yn, tau)
    # Defaults are the values used in the paper; HP_* environment variables only serve the sensitivity check
    # of Online Supplement Table A11. The censored-loss branch (M4, U3) keeps its own rate and rounds.
    p = dict(learning_rate=float(os.environ.get("HP_LR", "0.05")), num_leaves=int(os.environ.get("HP_NL", "63")),
             min_data_in_leaf=int(os.environ.get("HP_MD", "200")), feature_fraction=0.8,
             bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    if custom:
        c = np.zeros(len(yn), int) if cens is None else cens
        p.update(objective=cens_obj(tau, yn, c), learning_rate=0.1)
        rounds = 500
    else:
        p.update(objective="quantile", alpha=tau)
        rounds = int(os.environ.get("HP_NR", "400"))
    m = lgb.train(p, lgb.Dataset(X_tr, yn, init_score=np.full(len(yn), init)), num_boost_round=rounds)
    return np.maximum((m.predict(X_te) + init) * s_te, 0)


def main(path, out):
    df = pd.read_parquet(path)
    df = recover(df)
    print("recoverable censored days:", df.loc[df.censored == 1, "rec_ok"].mean().round(3), flush=True)
    F = {k: make_features(df, k) for k in ["sales", "recovered"]}
    start = df.dt.min() + pd.Timedelta(days=28)
    tr = ((df.dt >= start) & (df.dt < SPLIT)).values
    te = (df.dt >= SPLIT).values
    y_te, c_te = df.sales.values[te], df.censored.values[te]
    rows = []
    for tau in TAUS:
        runs = {
            "M1_naive": (F["sales"], df.sales.values, tr, None, False),
            "M1c_naive_custom": (F["sales"], df.sales.values, tr, None, True),
            "M2_drop": (F["sales"], df.sales.values, tr & (df.censored.values == 0), None, False),
            "M3a_recover": (F["recovered"], df.recovered.values, tr & (df.rec_ok.values == 1), None, False),
            "M4_censored": (F["sales"], df.sales.values, tr, df.censored.values, True),
        }
        for name, (X, y, m, c, cu) in runs.items():
            q = fit_predict(X[m], y[m], X[te], tau, None if c is None else c[m], cu)
            unc = c_te == 0
            lu = tau * np.maximum(y_te - q, 0) + (1 - tau) * np.maximum(q - y_te, 0)
            lb = tau * np.maximum(y_te - q, 0)
            tot = np.where(unc, lu, lb)
            rows.append(dict(method=name, tau=tau, E_unc=lu[unc].mean(), E_lb=lb[~unc].mean(),
                             E_tot=tot.mean(), csl_unc=(y_te[unc] <= q[unc]).mean(),
                             below_lb=(q[~unc] < y_te[~unc]).mean(), mean_q=q.mean()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
