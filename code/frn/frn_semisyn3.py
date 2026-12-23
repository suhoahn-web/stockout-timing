"""Semi-synthetic experiment on FreshRetailNet: real demand paths & real intraday shapes,
synthetic censoring with KNOWN truth.
Pseudo-true demand D = observed sales on uncensored days, profile-recovered on censored days
(fallback: series rolling median). Legacy stocking rule S_t = round(mean28(sales) * (1+safety_i)),
safety_i ~ U(0,1.2) (same rule as the pure simulation). Sales = min(D,S); stockout hour from the
day's real hourly shape (own shape if the real day was uncensored, else series profile).
Then the same LightGBM pipeline (M1, M3a, M4, ORA) and evaluation against the known D."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os
import numpy as np
import pandas as pd
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp

fp_np = np
TAUS = [0.9]
hcols = [f"h{h}" for h in range(16)]


def build(df, seed=0):
    rng = np.random.default_rng(seed)
    df = fp.recover(df)
    D = pd.Series(np.where(df.censored == 1, df.recovered, df.sales), index=df.index)
    med = D.groupby(df.series).transform(lambda x: x.rolling(28, min_periods=1).median().bfill())
    D = D.fillna(med).fillna(0).values
    # hourly shape for each day
    tr = (df.dt < fp.SPLIT) & (df.censored == 0)
    prof = df[tr].groupby("series")[hcols].sum()
    prof = prof.div(prof.sum(1).replace(0, np.nan), axis=0).fillna(1 / 16)
    own = df[hcols].values
    tot = own.sum(1, keepdims=True)
    use_own = ((df.censored.values == 0) & (tot[:, 0] > 0))[:, None]
    shape = np.where(use_own, own / np.where(tot > 0, tot, 1), prof.loc[df.series].values)
    # sequential legacy stocking per series
    df = df[["series", "dt"] + [c for c in df.columns if c not in hcols + ["series", "dt"]]].copy()
    df["demand"] = D
    sales = np.zeros(len(df)); stock = np.zeros(len(df))
    saf = dict(zip(df.series.unique(), rng.uniform(0, 1.2, df.series.nunique())))
    for s, idx in df.groupby("series").indices.items():
        d = D[idx]; sl = np.zeros(len(idx)); st = np.zeros(len(idx))
        for i in range(len(idx)):
            base = sl[max(0, i - 28):i].mean() if i >= 7 else d[:7].mean()
            st[i] = np.round(base * (1 + saf[s]), 1)
            sl[i] = min(d[i], st[i])
        sales[idx] = sl; stock[idx] = st
    cens = (D > stock + 1e-9).astype(int)
    cum = np.cumsum(shape * D[:, None], 1)
    hit = cum >= stock[:, None] - 1e-9
    so = np.where(cens == 1, hit.argmax(1), 16)
    hourly = np.diff(np.concatenate([np.zeros((len(df), 1)), np.minimum(cum, stock[:, None])], 1), axis=1)
    for j, c in enumerate(hcols):
        df[c] = hourly[:, j]
    df["real_cens"] = df["censored"].values
    df["sales"] = sales; df["censored"] = cens; df["so_hour"] = so
    df = df.drop(columns=["recovered", "rec_ok"])
    return df


def mi_fit(df, X, tr, te, tau, K=3, seed=0):
    """Multiple imputation: censored-day demand = sales + Poisson(lam_hat*(1-share)) * gamma noise."""
    rng = np.random.default_rng(seed)
    m = tr & (df.rec_ok.values == 1)
    cens = df.censored.values == 1
    lam = df.recovered.values
    extra = np.where(cens, np.maximum(lam - df.sales.values, 0), 0)
    extra = np.clip(np.nan_to_num(extra, nan=0.0, posinf=0.0), 0, 1e4)
    Xs, ys, ws = [], [], []
    for k in range(K):
        R = rng.poisson(extra * rng.gamma(4, 1 / 4, len(extra)) + 1e-9)
        Xs.append(X[m]); ys.append(df.sales.values[m] + np.where(cens[m], R[m], 0))
    Xtr = pd.concat(Xs); ytr = np.concatenate(ys)
    return fp.fit_predict(Xtr, ytr, X[te], tau)


def m5_fit(df, X, tr, te, tau):
    from scipy.stats import nbinom
    import lightgbm as lgb
    m = tr & (df.rec_ok.values == 1)
    cens = (df.censored.values == 1)[m]
    y = df.sales.values[m].astype(float)
    mu = np.where(cens, np.maximum(df.recovered.values[m] - y, 0), 0)
    mu = np.clip(np.nan_to_num(mu, nan=0.0, posinf=0.0), 0, 1e4)
    p = 4.0 / (4.0 + np.maximum(mu, 1e-6))
    s_tr = np.maximum(X[m]["rm28"].fillna(X[m]["rm28"].median()).values, 0.05)
    s_te = np.maximum(X[te]["rm28"].fillna(X[m]["rm28"].median()).values, 0.05)
    def obj(preds, data):
        q = preds * s_tr
        k = np.floor(q - y)
        Fc = np.where(k < 0, 0.0, nbinom.cdf(np.maximum(k, 0), 4.0, p))
        F = np.where(cens, Fc, (q >= y).astype(float))
        return F - tau, np.ones_like(preds)
    yn = df.recovered.values[m] / s_tr
    init = np.quantile(yn, tau)
    prm = dict(learning_rate=0.1, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0, objective=obj)
    b = lgb.train(prm, lgb.Dataset(X[m], yn, init_score=np.full(len(yn), init)), num_boost_round=500)
    return np.maximum((b.predict(X[te]) + init) * s_te, 0)


def main(path, out):
    df = build(pd.read_parquet(path))
    print("synthetic censoring rate:", df.censored.mean().round(3), flush=True)
    df = fp.recover(df)
    print("recoverable:", df.loc[df.censored == 1, "rec_ok"].mean().round(3), flush=True)
    F = {k: fp.make_features(df, k) for k in ["sales", "recovered", "demand"]}
    start = df.dt.min() + pd.Timedelta(days=28)
    tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values
    te = (df.dt >= fp.SPLIT).values
    d_te = df.demand.values[te]
    ru = df.real_cens.values[te] == 0
    rows = []
    QS = {"series": df.series.values[te], "real_unc": ru}
    for tau in TAUS:
        runs = {
            "ORA_oracle": (F["demand"], df.demand.values, tr, None, False),
            "M1_naive": (F["sales"], df.sales.values, tr, None, False),
            "M3a_recover": (F["recovered"], df.recovered.values, tr & (df.rec_ok.values == 1), None, False),
            "M4_censored": (F["sales"], df.sales.values, tr, df.censored.values, True),
        }
        for name, spec in ([("M5", None)] if os.environ.get('ONLY_M5') else [("M3c_MI", None)] if os.environ.get('ONLY_MI') else list(runs.items()) + [("M3c_MI", None), ("M5", None)]):
            if name in ("M3c_MI", "M5"):
                q = mi_fit(df, F["recovered"], tr, te, tau) if name == "M3c_MI" else m5_fit(df, F["recovered"], tr, te, tau)
                cost = tau * np.maximum(d_te - q, 0) + (1 - tau) * np.maximum(q - d_te, 0)
                rows.append(dict(method=name, tau=tau, cost=cost.mean(), csl=(d_te <= q).mean(),
                                 lost=np.maximum(d_te - q, 0).sum() / d_te.sum(),
                                 waste=np.maximum(q - d_te, 0).sum() / d_te.sum(), mean_q=q.mean(),
                                 cost_realunc=cost[ru].mean(), cost_realcens=cost[~ru].mean()))
                print(rows[-1], flush=True); QS[name] = cost; pd.DataFrame(QS).to_parquet(out + '.rows.parquet'); continue
            X, y, m, c, cu = spec
            q = fp.fit_predict(X[m], y[m], X[te], tau, None if c is None else c[m], cu)
            cost = tau * np.maximum(d_te - q, 0) + (1 - tau) * np.maximum(q - d_te, 0)
            rows.append(dict(method=name, tau=tau, cost=cost.mean(), csl=(d_te <= q).mean(),
                             lost=np.maximum(d_te - q, 0).sum() / d_te.sum(),
                             waste=np.maximum(q - d_te, 0).sum() / d_te.sum(), mean_q=q.mean(), cost_realunc=cost[ru].mean(), cost_realcens=cost[~ru].mean()))
            print(rows[-1], flush=True)
            QS[name] = cost; pd.DataFrame(QS).to_parquet(out + '.rows.parquet')
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])


