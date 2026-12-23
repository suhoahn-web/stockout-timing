"""VALIDATION-WINDOW copy of code/maintable/main_table.py (review item A, selection rule).
Identical panel (built with the original SPLIT), but the methods only see data before VAL = SPLIT - VALDAYS days;
the test-period rows are dropped; models are evaluated on [VAL, SPLIT). Used only to choose the rule threshold.
Original docstring:
Main-table run (Huber et al. 2019, EJOR, Table 4 format): every method at every target service level.
Panel: semi-synthetic FreshRetailNet-LT (2,000 long series), truth drawn from NB(r=3) (frn_semisyn_nb.build).
  PANEL=calib : stocking rule with a minimum stock (STOCK_MIN=0.5, STOCK_ABS=0.5) -> matches real stockout stats
  PANEL=nb    : original NB semi-synthetic (no minimum stock)
Methods (LightGBM global quantile model unless noted; identical features/hyper-parameters to earlier runs):
  ORA  oracle, trained on true demand (upper bound)
  M1   sales as demand;  M4 censored (Powell-type) pinball on sales
  U0   intraday recovery of late stockouts, opening stockouts dropped (=M3a)
  U1   as U0, opening-stockout history marked missing
  U2   recommended: opening stockouts imputed by NB truncated above sales around the trailing 28-day level (5 draws)
  U2em as U2 with the level estimated by EM (extension)
  U3   hybrid censored loss on opening stockouts
  TKF  Tobit Kalman filter, series by series (Trapero et al. 2024): local level + day-of-week, censored at sales
  KF   same state space model, plain Kalman filter on sales (censoring ignored)
Outputs: <out>.csv (cost, achieved SL, by day type) and <out>.rows.parquet (daily cost per method x tau, with series id,
for the series-level Wilcoxon tests) and <out>.q.parquet (quantile forecasts)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os, time
sys.path.insert(0, _ROOT + "/code/frn"); sys.path.insert(0, _ROOT + "/code/tobit")
seed = int(sys.argv[1]); out = sys.argv[2]
PANEL = os.environ.get("PANEL", "calib")
if PANEL == "calib":
    os.environ["STOCK_MIN"] = "0.5"; os.environ["STOCK_ABS"] = "0.5"
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import nbinom
import frn_pilot as fp
from frn_semisyn_nb import build
from tkf_panel import predict_panel

TAUS = [float(x) for x in os.environ.get("TAUS", "0.5,0.6,0.7,0.8,0.9,0.95,0.99").split(",")]
METHODS = os.environ.get("METHODS", "TKF,ORA,M1,M4,U0,U1,U2,U2em,U3").split(",")
SUB = os.environ.get("FRN_SUB", _ROOT + "/data/frn_sub.parquet")
t0 = time.time()
VALDAYS = int(os.environ.get("VALDAYS", "56"))
panel = build(pd.read_parquet(SUB), seed)
ORIG_SPLIT = fp.SPLIT; fp.SPLIT = ORIG_SPLIT - pd.Timedelta(days=VALDAYS)
panel = panel[panel.dt < ORIG_SPLIT].reset_index(drop=True)
df = fp.recover(panel).sort_values(["series", "dt"]).reset_index(drop=True)
print("VAL window", fp.SPLIT.date(), "->", ORIG_SPLIT.date(), flush=True)
cens = df.censored.values == 1; ok = df.rec_ok.values == 1; U = cens & ~ok; s = df.sales.values; g = df.series.values
print(PANEL, seed, "rows", len(df), "censored", cens.mean().round(4), "unrec", U.mean().round(4), flush=True)
df["rec_nan"] = np.where(U, np.nan, df.recovered.fillna(df.sales))
R = 3.0
def cond_mean(m):
    p = R / (R + m); sf = np.floor(s).astype(int); part = np.zeros_like(m)
    for k in range(int(sf.max()) + 1):
        part += np.where(k <= sf, k * nbinom.pmf(k, R, p), 0.0)
    tail = np.maximum(1 - nbinom.cdf(sf, R, p), 1e-12)
    return np.maximum((m - part) / tail, sf + 1)
def lvl28(x):
    ser = pd.Series(x).groupby(g)
    m = ser.transform(lambda z: z.shift(1).rolling(28, min_periods=3).mean())
    return np.maximum(m.fillna(pd.Series(x).groupby(g).transform("mean")).fillna(0.5).values, 0.05)
base = df.recovered.fillna(df.sales).values.astype(float)
m28 = lvl28(df.rec_nan.values)
mem = m28.copy()
for it in range(20):   # EM level (lgbm_unrec2.py WIN=em_28)
    mn = lvl28(np.where(U, cond_mean(mem), base)); dd = np.max(np.abs(mn - mem)); mem = mn
    if dd < 1e-3: break
def drawer(m, rs):
    p = R / (R + m); Fs = nbinom.cdf(np.floor(s), R, p); rng = np.random.default_rng(rs)
    def draw():
        u = Fs + rng.uniform(size=len(s)) * (1 - Fs)
        return np.maximum(nbinom.ppf(np.minimum(u, 1 - 1e-12), R, p), np.floor(s) + 1)
    return draw
draw28 = drawer(m28, 100 + seed); drawem = drawer(mem, 200 + seed)
EU28 = np.mean([draw28() for _ in range(20)], axis=0); EUem = np.mean([drawem() for _ in range(20)], axis=0)
df["rec_imp"] = np.where(U, EU28, base); df["rec_impem"] = np.where(U, EUem, base)
print("true D on U", df.demand.values[U].mean().round(3), "fill28", EU28[U].mean().round(3), "fillEM", EUem[U].mean().round(3), flush=True)
srcs = {"ORA": "demand", "M1": "sales", "M4": "sales", "U0": "recovered", "U1": "rec_nan", "U2": "rec_imp", "U2em": "rec_impem", "U3": "rec_nan"}
F = {v: fp.make_features(df, v) for k, v in srcs.items() if k in METHODS}
start = df.dt.min() + pd.Timedelta(days=28)
tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values; te = (df.dt >= fp.SPLIT).values
d_te = df.demand.values[te]; U_te = U[te]; C_te = cens[te]
recv = df.recovered.values; keep = tr & (~cens | ok)
early = (cens & ok)[te]  # recoverable (late) stockout days

def fit_w(X_tr, y_tr, w_tr, X_te, tau):
    a = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    b = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / a; init = np.quantile(yn, tau)
    prm = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
               feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    bst = lgb.train(prm, lgb.Dataset(X_tr, yn, weight=w_tr, init_score=np.full(len(yn), init)), num_boost_round=400)
    return np.maximum((bst.predict(X_te) + init) * b, 0)

rows = []; QS = {"series": g[te], "U_day": U_te, "cens_day": C_te}; QQ = {"series": g[te], "demand": d_te}
def record(name, tau, q):
    cost = tau * np.maximum(d_te - q, 0) + (1 - tau) * np.maximum(q - d_te, 0)
    rows.append(dict(panel=PANEL, seed=seed, tau=tau, method=name, cost=cost.mean(), csl=(d_te <= q).mean(), mean_q=q.mean(),
                     cost_Uday=cost[U_te].mean(), cost_recday=cost[early].mean(), cost_unc=cost[~C_te].mean()))
    QS[f"{name}_{tau}"] = cost; QQ[f"{name}_{tau}"] = q
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, f"{time.time()-t0:.0f}s", flush=True)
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
# appendix: TKF engine + stockout timing (C1 idea): late stockouts enter as recovered (uncensored) values,
# opening (unrecoverable) stockouts stay censored at sales -> Tobit handles only the days timing cannot recover
for nm, lg in (("TKFR", False), ("TKFlogR", True)):
    if nm in METHODS:
        hx = df[["series", "dt"]].copy(); hx["sales"] = base; hx["censored"] = U.astype(int)
        dd, qk = predict_panel(hx, fp.SPLIT, TAUS, log=lg, tag="R")
        assert (dd.series.values == g).all()
        for tau in TAUS:
            record(nm, tau, qk[f"{nm}_{tau}"].values[te])
        save()
# diagnostics: TKFlogO = log-TKF fitted on TRUE demand, no censoring (structural upper bound of the engine);
# TKFlogB = log-TKF with every stockout censored, late stockouts at the recovered value (a bound, not a point value)
if "TKFlogO" in METHODS:
    hx = df[["series", "dt"]].copy(); hx["sales"] = df.demand.values.astype(float); hx["censored"] = 0
    dd, qk = predict_panel(hx, fp.SPLIT, TAUS, log=True, tag="O"); assert (dd.series.values == g).all()
    for tau in TAUS:
        record("TKFlogO", tau, qk[f"TKFlogO_{tau}"].values[te])
    save()
if "TKFlogB" in METHODS:
    hx = df[["series", "dt"]].copy(); hx["sales"] = np.maximum(base, s); hx["censored"] = cens.astype(int)
    dd, qk = predict_panel(hx, fp.SPLIT, TAUS, log=True, tag="B"); assert (dd.series.values == g).all()
    for tau in TAUS:
        record("TKFlogB", tau, qk[f"TKFlogB_{tau}"].values[te])
    save()
# TKFlogI = stockout timing split inside the TKF engine: opening (unrecoverable) stockouts imputed with the U2
# conditional mean (trailing-28-day level, truncated NB), late stockouts kept censored at sales (Tobit)
if "TKFlogI" in METHODS:
    hx = df[["series", "dt"]].copy(); hx["sales"] = np.where(U, EU28, s); hx["censored"] = (cens & ~U).astype(int)
    dd, qk = predict_panel(hx, fp.SPLIT, TAUS, log=True, tag="I"); assert (dd.series.values == g).all()
    for tau in TAUS:
        record("TKFlogI", tau, qk[f"TKFlogI_{tau}"].values[te])
    save()
SKIP = ("TKF", "TKFlog", "TKFR", "TKFlogR", "TKFlogO", "TKFlogB", "TKFlogI")
for tau in TAUS:
    for name in [m for m in METHODS if m not in SKIP]:
        if name == "ORA":
            q = fp.fit_predict(F["demand"][tr], df.demand.values[tr], F["demand"][te], tau)
        elif name == "M1":
            q = fp.fit_predict(F["sales"][tr], s[tr], F["sales"][te], tau)
        elif name == "M4":
            q = fp.fit_predict(F["sales"][tr], s[tr], F["sales"][te], tau, df.censored.values[tr], custom=True)
        elif name == "U0":
            q = fp.fit_predict(F["recovered"][keep], recv[keep], F["recovered"][te], tau)
        elif name == "U1":
            q = fp.fit_predict(F["rec_nan"][keep], recv[keep], F["rec_nan"][te], tau)
        elif name in ("U2", "U2em"):
            src, dr = ("rec_imp", draw28) if name == "U2" else ("rec_impem", drawem)
            iu = np.where(tr & U)[0]; ik = np.where(keep)[0]
            Xs = [F[src].iloc[ik]]; ys = [recv[ik]]; ws = [np.ones(len(ik))]
            for k in range(5):
                Xs.append(F[src].iloc[iu]); ys.append(dr()[iu]); ws.append(np.full(len(iu), 0.2))
            q = fit_w(pd.concat(Xs), np.concatenate(ys), np.concatenate(ws), F[src][te], tau)
        elif name == "U3":
            ih = tr & (~cens | ok | U); yh = np.where(U, s, recv)
            q = fp.fit_predict(F["rec_nan"][ih], yh[ih], F["rec_nan"][te], tau, U[ih].astype(int), custom=True)
        record(name, tau, q)
        save()
print("done", f"{time.time()-t0:.0f}s")
