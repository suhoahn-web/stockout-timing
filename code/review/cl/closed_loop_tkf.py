"""Review 2-1: closed loop with the TKF and TKFlog baselines (same panel, series, test days, tau, retraining and stock
rounding as code/frn/closed_loop.py). Each series is simulated on its own (TKF is a per-series model): every RETRAIN days
the variances are re-estimated by ML on the history so far (sales, censored at sales on stockout days, which the method's
own stock generated); every day the filter runs on the history up to t-1 and the stock is q_t = tau-quantile (rounded to 0.1).
Outputs <out>.csv (per day, same columns as results/cl_s*.csv) and <out>.series.parquet (per series-day)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))))  # package root
import sys, os, math
seed = int(sys.argv[1]); out = sys.argv[2]
os.environ["STOCK_MIN"] = os.environ.get("STOCK_MIN", "0.5"); os.environ["STOCK_ABS"] = os.environ.get("STOCK_ABS", "0.5")
os.environ["SAVE_SHAPE"] = "1"
sys.path.insert(0, _ROOT + "/code/frn"); sys.path.insert(0, _ROOT + "/code/review/cl"); sys.path.insert(0, _ROOT + "/code/tobit")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import norm
import frn_pilot as fp
from frn_semisyn_nb import build
from tkf import tkfv_run, tkfv_fit, ll_dow_system, VAR
TAU = float(os.environ.get("TAU", "0.9")); NSER = int(os.environ.get("NSER", "500")); RETRAIN = int(os.environ.get("RETRAIN", "28"))
METHODS = os.environ.get("METHODS", "TKF,TKFlog").split(",")
raw = pd.read_parquet(_ROOT + "/data/frn_sub.parquet")
keep_s = np.random.default_rng(seed).choice(raw.series.unique(), NSER, replace=False)
base_df = build(raw[raw.series.isin(keep_s)].reset_index(drop=True), seed).sort_values(["series", "dt"]).reset_index(drop=True)
hc = [f"h{h}" for h in range(16)]; sc = [f"s{h}" for h in range(16)]
tr0 = (base_df.dt < fp.SPLIT) & (base_df.censored == 0)
prof = base_df[tr0].groupby("series")[hc].sum(); prof = prof.div(prof.sum(axis=1).replace(0, np.nan), axis=0).fillna(1 / 16)
dates = np.sort(base_df.dt.unique()); test_days = dates[dates >= np.datetime64(fp.SPLIT)]
print("series", NSER, "test days", len(test_days), "pre-test censoring", round(base_df.censored[base_df.dt < fp.SPLIT].mean(), 3), flush=True)
VARIANT = VAR["mixed"]; z = norm.ppf(TAU)

def sim(args):
    sid, D, sales, cens, dow, shp, prf, ntr0, log = args
    y = sales.astype(float).copy(); c = cens.copy(); n = len(y)
    T, Z, qidx = ll_dow_system(np.concatenate([dow, [(dow[-1] + 1) % 7]]))
    CB = np.concatenate([[0.0], np.cumsum(prf)])
    res = []
    for i in range(ntr0, n):
        k = i - ntr0
        x = np.log1p(np.maximum(y[:i], 0)) if log else y[:i]
        S = np.where(c[:i], x, np.inf)
        if k % RETRAIN == 0:
            s2 = max(np.var(x), 0.05); a0 = np.zeros(7); a0[0] = x[:14].mean(); P0 = np.diag([s2 * 10] + [s2] * 6)
            x0 = np.array([math.log(s2) - 4, math.log(s2)])
            lp, _ = tkfv_fit(x, S, T, Z[:i + 1], qidx, a0, P0, VARIANT, 14, x0, 400)
            Qm = np.zeros((7, 7)); Qm[0, 0] = math.exp(lp[0]); H = math.exp(lp[1])
        _, f, F = tkfv_run(x, S, T, Z[:i + 1], Qm, H, a0, P0, VARIANT, 0)
        qq = f[i] + z * math.sqrt(F[i]); q = max(math.expm1(qq) if log else qq, 0.0); q = round(q, 1)
        d = D[i]; sl = min(d, q); ce = d > q + 1e-9
        if ce:
            cum = np.cumsum(shp[i] * d); so = int(np.argmax(cum >= q - 1e-9))
            unrec = CB[so] < 0.15
        else:
            unrec = False
        y[i] = sl; c[i] = ce
        res.append((sid, k, d, q, sl, ce, unrec, TAU * max(d - q, 0) + (1 - TAU) * max(q - d, 0)))
    return res

allrows = []
for meth in METHODS:
    jobs = []
    for sid, idx in base_df.groupby("series", sort=False).indices.items():
        d = base_df.iloc[np.sort(idx)]
        jobs.append((sid, d.demand.values, d.sales.values, d.censored.values == 1, d.dt.dt.dayofweek.values, d[sc].values,
                     prof.loc[sid].values, int((d.dt < fp.SPLIT).sum()), meth == "TKFlog"))
    with Pool(4) as p:
        res = p.map(sim, jobs, chunksize=4)
    r = pd.DataFrame([x for rr in res for x in rr], columns=["series", "day", "D", "q", "sales", "cens", "unrec", "cost"]); r["method"] = meth
    allrows.append(r)
    agg = r.groupby("day").apply(lambda g: pd.Series(dict(cost=g.cost.mean(), csl=(g.D <= g.q).mean(), fill=g.sales.sum() / max(g.D.sum(), 1e-9),
                                                         stockout=g.cens.mean(), unrec=g.unrec.mean(), mean_q=g.q.mean(), mean_D=g.D.mean())))
    print(meth, agg.mean().round(4).to_dict(), flush=True)
S_ = pd.concat(allrows); S_["seed"] = seed; S_.to_parquet(out + ".series.parquet")
A = S_.groupby(["method", "day"]).apply(lambda g: pd.Series(dict(cost=g.cost.mean(), csl=(g.D <= g.q).mean(), fill=g.sales.sum() / max(g.D.sum(), 1e-9),
                                                                stockout=g.cens.mean(), unrec=g.unrec.mean(), mean_q=g.q.mean(), mean_D=g.D.mean()))).reset_index()
A.insert(0, "seed", seed); A.to_csv(out + ".csv", index=False)
A["period"] = A.day // 28
print(A.groupby(["method", "period"]).cost.mean().unstack().round(4))
