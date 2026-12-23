"""REAL FreshRetailNet-LT (2,000 series, frn_sub.parquet): TKF/KF baselines and LightGBM M1/U0/U2(28) at all target SLs.
Truth is unknown on stockout days, so as in real_unrec_fc.py we report three costs with known, opposite biases:
  unc  : uncensored test days, truth = sales (low-demand days; favours LOW forecasts)
  late : recoverable stockouts at/after 18:00 (so_hour >= 12), truth ~ intraday-recovered demand (favours HIGH forecasts)
  lb   : all censored test days, Powell lower bound tau*max(sales - q, 0)
U2 here uses the Gamma(k=3) truncated imputation around the trailing-28-day level, identical to real_unrec_fc.py U2_28.
Outputs <out>.csv and <out>.rows.parquet (daily cost columns <method>_<tau>_{unc,late,lb}, NaN where not applicable)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os, time
sys.path.insert(0, _ROOT + "/code/frn"); sys.path.insert(0, _ROOT + "/code/tobit")
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.special import gammaincc
from scipy.stats import gamma as G
import frn_pilot as fp
from tkf_panel import predict_panel
out = sys.argv[1]
TAUS = [float(x) for x in os.environ.get("TAUS", "0.5,0.6,0.7,0.8,0.9,0.95,0.99").split(",")]
METHODS = os.environ.get("METHODS", "TKF,M1,M4,U0,U2").split(",")
K = 3.0; t0 = time.time()
df = fp.recover(pd.read_parquet(os.environ.get("FRN_SUB", _ROOT + "/data/frn_sub.parquet"))).sort_values(["series", "dt"]).reset_index(drop=True)
cens = df.censored.values == 1; ok = df.rec_ok.values == 1; U = cens & ~ok; g = df.series.values; s = df.sales.values
print("rows", len(df), "censored", cens.mean().round(4), "U", U.mean().round(4), flush=True)
base = np.where(U, np.nan, df.recovered.fillna(df.sales).values)
lv = pd.Series(base).groupby(g).transform(lambda v: v.shift(1).rolling(28, min_periods=3).mean())
m = np.maximum(lv.fillna(pd.Series(base).groupby(g).transform("mean")).fillna(0.5).values, 0.05)
th = m / K
fill = np.maximum(m * gammaincc(K + 1, s / th) / np.maximum(gammaincc(K, s / th), 1e-12), s)
df["hist_U0"] = df.recovered.fillna(df.sales); df["hist_U2"] = np.where(U, fill, df.recovered.fillna(df.sales))
start = df.dt.min() + pd.Timedelta(days=28)
tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values; te = (df.dt >= fp.SPLIT).values
s_te = s[te]; c_te = cens[te]; late_te = c_te & ok[te] & (df.so_hour.values[te] >= 12); rec_te = df.recovered.values[te]
keep = tr & (~cens | ok); ik = np.where(keep)[0]; iu = np.where(tr & U)[0]
rows = []; QS = {"series": g[te], "unc": ~c_te, "late": late_te, "cens": c_te}; QQ = {"series": g[te]}

def fit_w(X_tr, y_tr, w_tr, X_te, tau):
    a = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    b = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / a; init = np.quantile(yn, tau)
    prm = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
               feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    bst = lgb.train(prm, lgb.Dataset(X_tr, yn, weight=w_tr, init_score=np.full(len(yn), init)), num_boost_round=400)
    return np.maximum((bst.predict(X_te) + init) * b, 0)

def record(name, tau, q):
    pin = lambda y: tau * np.maximum(y - q, 0) + (1 - tau) * np.maximum(q - y, 0)
    cu = np.where(~c_te, pin(s_te), np.nan); cl = np.where(late_te, pin(np.nan_to_num(rec_te)), np.nan)
    lb = np.where(c_te, tau * np.maximum(s_te - q, 0), np.nan)
    rows.append(dict(tau=tau, method=name, cost_unc=np.nanmean(cu), csl_unc=(s_te[~c_te] <= q[~c_te]).mean(),
                     cost_late=np.nanmean(cl), csl_late=(rec_te[late_te] <= q[late_te]).mean(), lb_cens=np.nanmean(lb),
                     q_all=q.mean(), q_U=q[U[te]].mean()))
    QS[f"{name}_{tau}_unc"] = cu; QS[f"{name}_{tau}_late"] = cl; QS[f"{name}_{tau}_lb"] = lb; QQ[f"{name}_{tau}"] = q
    print({k: (round(float(v), 4) if not isinstance(v, str) else v) for k, v in rows[-1].items()}, f"{time.time()-t0:.0f}s", flush=True)
def save():
    pd.DataFrame(rows).to_csv(out + ".csv", index=False); pd.DataFrame(QS).to_parquet(out + ".rows.parquet")
    pd.DataFrame(QQ).to_parquet(out + ".q.parquet")

if "TKF" in METHODS:
    dd, qk = predict_panel(df[["series", "dt", "sales", "censored"]], fp.SPLIT, TAUS)
    assert (dd.series.values == g).all()
    for tau in TAUS:
        record("TKF", tau, qk[f"TKF_{tau}"].values[te]); record("KF", tau, qk[f"KF_{tau}"].values[te])
    save()
if "TKFlog" in METHODS:   # appendix: TKF on log(1+sales), censored at log(1+sales); quantiles back-transformed
    dd, qk = predict_panel(df[["series", "dt", "sales", "censored"]], fp.SPLIT, TAUS, log=True)
    assert (dd.series.values == g).all()
    for tau in TAUS:
        record("TKFlog", tau, qk[f"TKFlog_{tau}"].values[te]); record("KFlog", tau, qk[f"KFlog_{tau}"].values[te])
    save()
for nm, lg in (("TKFR", False), ("TKFlogR", True)):   # TKF engine + stockout timing (see main_table.py)
    if nm in METHODS:
        hx = df[["series", "dt"]].copy(); hx["sales"] = df.hist_U0.values.astype(float); hx["censored"] = U.astype(int)
        dd, qk = predict_panel(hx, fp.SPLIT, TAUS, log=lg, tag="R")
        assert (dd.series.values == g).all()
        for tau in TAUS:
            record(nm, tau, qk[f"{nm}_{tau}"].values[te])
        save()
if "TKFlogI" in METHODS:   # timing split in the TKF engine: opening stockouts imputed (U2 fill), late ones censored
    hx = df[["series", "dt"]].copy(); hx["sales"] = np.where(U, fill, s).astype(float); hx["censored"] = (cens & ~U).astype(int)
    dd, qk = predict_panel(hx, fp.SPLIT, TAUS, log=True, tag="I"); assert (dd.series.values == g).all()
    for tau in TAUS:
        record("TKFlogI", tau, qk[f"TKFlogI_{tau}"].values[te])
    save()
SKIP = ("TKF", "TKFlog", "TKFR", "TKFlogR", "TKFlogI")
F = {}
for name in [x for x in METHODS if x not in SKIP]:
    if name in ("M1", "M4"):
        F[name] = fp.make_features(df, "sales")
    else:
        F[name] = fp.make_features(df, "hist_" + name)
for tau in TAUS:
    for name in [x for x in METHODS if x not in SKIP]:
        X = F[name]
        if name == "M1":
            q = fp.fit_predict(X[tr], s[tr], X[te], tau)
        elif name == "M4":
            q = fp.fit_predict(X[tr], s[tr], X[te], tau, df.censored.values[tr], custom=True)
        elif name == "U0":
            q = fit_w(X.iloc[ik], df.recovered.values[ik], np.ones(len(ik)), X[te], tau)
        else:
            rng = np.random.default_rng(7); Fs = G.cdf(s, K, scale=th)
            Xs, ys, ws = [X.iloc[ik]], [df.recovered.values[ik]], [np.ones(len(ik))]
            for k in range(5):
                u = Fs + rng.uniform(size=len(s)) * (1 - Fs)
                dr = np.maximum(G.ppf(np.minimum(u, 1 - 1e-9), K, scale=th), s)
                Xs.append(X.iloc[iu]); ys.append(dr[iu]); ws.append(np.full(len(iu), 0.2))
            q = fit_w(pd.concat(Xs), np.concatenate(ys), np.concatenate(ws), X[te], tau)
        record(name, tau, q); save()
print("done", f"{time.time()-t0:.0f}s")
