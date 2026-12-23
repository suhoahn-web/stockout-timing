"""Handling UNRECOVERABLE stockout days (censored & intraday share < 0.15, mostly out at opening).
U0 (=M3a): unrec days dropped from training targets; history input uses their sales (≈0).
U1: same targets, but history input marks unrec days as missing (NaN) instead of sales.
U2: conditional imputation: D ~ NB(mean m, r=3) truncated to D > sales, m = trailing 28-day mean of
    non-unrec demand (recovered/uncensored); K=5 weighted copies as targets; history input = E[D|D>s].
U3: hybrid loss: recovered/uncensored rows -> pinball; unrec rows -> censored (Powell) pinball at sales;
    history input as U1.
Evaluation vs true demand, all test days, plus split by test-day type."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import nbinom, wilcoxon
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp
from frn_semisyn_nb import build

seed = int(sys.argv[1]); out = sys.argv[2]
TAUS = [float(x) for x in os.environ.get("TAUS", "0.9,0.8,0.95").split(",")]
df = fp.recover(build(pd.read_parquet(_ROOT + "/data/frn_sub.parquet"), seed))
cens = df.censored.values == 1; U = cens & (df.rec_ok.values == 0)
df["rec_nan"] = np.where(U, np.nan, df.recovered.fillna(df.sales))
WIN = os.environ.get("WIN", "28")
def cond_mean(m, s, r=3.0):
    """E[D | D > s] for D ~ NB(mean m, shape r), s = floor(sales)."""
    p = r / (r + m); sf = np.floor(s).astype(int)
    part = np.zeros_like(m); K = int(sf.max()) if len(sf) else 0
    for k in range(K + 1):
        part += np.where(k <= sf, k * nbinom.pmf(k, r, p), 0.0)
    tail = np.maximum(1 - nbinom.cdf(sf, r, p), 1e-12)
    return np.maximum((m - part) / tail, sf + 1)

if WIN.startswith("em"):
    Umask = (df.censored.values == 1) & (df.rec_ok.values == 0)
    base = df.recovered.fillna(df.sales).values.astype(float)
    def level(x):
        ser = pd.Series(x, index=df.index).groupby(df.series)
        if WIN == "em_exp":
            return ser.transform(lambda z: z.shift(1).expanding(min_periods=3).mean())
        return ser.transform(lambda z: z.shift(1).rolling(28, min_periods=3).mean())
    filled = np.where(Umask, np.nan, base)
    m = level(filled).fillna(pd.Series(filled, index=df.index).groupby(df.series).transform("mean")).fillna(0.5).values
    for it in range(int(os.environ.get("ITER", "8"))):
        m = np.maximum(m, 0.05)
        filled = np.where(Umask, cond_mean(m, df.sales.values), base)
        m_new = level(filled).fillna(pd.Series(filled, index=df.index).groupby(df.series).transform("mean")).fillna(0.5).values
        print("EM iter", it, "mean m on U", round(float(np.mean(m_new[Umask])), 3), "mean fill on U", round(float(np.mean(filled[Umask])), 3), flush=True)
        if np.max(np.abs(m_new - m)) < 1e-3:
            m = m_new; break
        m = m_new
elif WIN == "unc":
    unc_only = pd.Series(np.where(df.censored.values == 0, df.sales.values, np.nan), index=df.index)
    m = unc_only.groupby(df.series).transform(lambda x: x.shift(1).expanding(min_periods=3).mean())
elif WIN == "exp":
    m = df.groupby("series").rec_nan.transform(lambda x: x.shift(1).expanding(min_periods=3).mean())
else:
    m = df.groupby("series").rec_nan.transform(lambda x: x.shift(1).rolling(int(WIN), min_periods=3).mean())
if not WIN.startswith("em"):
    m = m.fillna(df.groupby("series").rec_nan.transform("mean")).fillna(0.5).values
m = np.maximum(m, 0.05); r = 3.0; p = r / (r + m)
s = df.sales.values
Fs = nbinom.cdf(np.floor(s), r, p)  # P(D <= s)
rng = np.random.default_rng(100 + seed)
def draw():
    u = Fs + rng.uniform(size=len(s)) * (1 - Fs)
    return np.maximum(nbinom.ppf(np.minimum(u, 1 - 1e-12), r, p), np.floor(s) + 1)
EU = np.mean([draw() for _ in range(20)], axis=0)
df["rec_imp"] = np.where(U, EU, df.recovered.fillna(df.sales))
print("unrec share", U.mean().round(3), "mean true D on U", df.demand.values[U].mean().round(2),
      "mean E[D|D>s] on U", EU[U].mean().round(2), flush=True)
F = {k: fp.make_features(df, k) for k in ["rec_imp"]}
start = df.dt.min() + pd.Timedelta(days=28)
tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values
te = (df.dt >= fp.SPLIT).values
d_te = df.demand.values[te]; U_te = U[te]; C_te = cens[te]
recv = df.recovered.values; ok = df.rec_ok.values == 1

def fit_w(X_tr, y_tr, w_tr, X_te, tau):
    s_tr = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    s_te = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / s_tr; init = np.quantile(yn, tau)
    prm = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
               feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    b = lgb.train(prm, lgb.Dataset(X_tr, yn, weight=w_tr, init_score=np.full(len(yn), init)), num_boost_round=400)
    return np.maximum((b.predict(X_te) + init) * s_te, 0)

rows = []; QS = {"series": df.series.values[te], "U_day": U_te, "cens_day": C_te}
for tau in TAUS:
    keep = tr & (~cens | ok)  # uncensored + recoverable
    res = {}

    # U2: K=5 truncated-NB copies on unrec days
    iu = np.where(tr & U)[0]; ik = np.where(keep)[0]
    Xs = [F["rec_imp"].iloc[ik]]; ys = [recv[ik]]; ws = [np.ones(len(ik))]
    for k in range(5):
        Xs.append(F["rec_imp"].iloc[iu]); ys.append(draw()[iu]); ws.append(np.full(len(iu), 0.2))
    res["U2_condimp"] = fit_w(pd.concat(Xs), np.concatenate(ys), np.concatenate(ws), F["rec_imp"][te], tau)
    # U3: hybrid censored loss on unrec days
    for name, q in res.items():
        cost = tau * np.maximum(d_te - q, 0) + (1 - tau) * np.maximum(q - d_te, 0)
        rows.append(dict(seed=seed, tau=tau, method=name, cost=cost.mean(), csl=(d_te <= q).mean(), mean_q=q.mean(),
                         cost_Uday=cost[U_te].mean(), cost_recday=cost[C_te & ~U_te].mean(), cost_unc=cost[~C_te].mean()))
        QS[f"{name}_{tau}"] = cost
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False); pd.DataFrame(QS).to_parquet(out + ".rows.parquet")
