"""Recovery UNCERTAINTY on recoverable stockout days (semi-synthetic, calibrated to real stockout statistics via
STOCK_MIN/STOCK_ABS env; truth known). All methods use the recommended U-day treatment (U2: truncated NB around
trailing-28-day level, 5 weighted draws). They differ only in how recoverable censored days enter training:
  R0 point   : target = intraday-recovered value (current method)
  R1 MI      : 5 weighted copies, target = rec * exp(e), e ~ empirical log(actual/recovered) in the same
               observed-share band, estimated by pseudo-censoring training-period UNCENSORED days at cutoffs drawn
               from the panel's own recoverable stockout hours (no use of the truth); floored at sales
  R2 biascorr: target = rec * band bias factor (sum actual / sum recovered from the same pseudo-censoring)
  R3 thresh30: recoverable days with observed share < 0.30 treated like unrecoverable days (U2 imputation)
History input: point recovery (R0-R2), and for R3 the U2 fill on the re-classified days.
Evaluation vs true demand, all test days; also split by test-day type."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import nbinom
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp
from frn_semisyn_nb import build

seed = int(sys.argv[1]); out = sys.argv[2]
TAUS = [float(x) for x in os.environ.get("TAUS", "0.9").split(",")]
df = fp.recover(build(pd.read_parquet(_ROOT + "/data/frn_sub.parquet"), seed)).sort_values(["series", "dt"]).reset_index(drop=True)
hc = [f"h{h}" for h in range(16)]
cens = df.censored.values == 1; ok = df.rec_ok.values == 1; s = df.sales.values; g = df.series.values
# observed share for each censored day (same profile as fp.recover)
trp = (df.dt < fp.SPLIT) & (df.censored == 0)
prof = df[trp].groupby("series")[hc].sum(); prof = prof.div(prof.sum(axis=1).replace(0, np.nan), axis=0).fillna(1 / 16)
P = prof.loc[df.series].values; cb = np.concatenate([np.zeros((len(P), 1)), np.cumsum(P, 1)], 1)
share = cb[np.arange(len(P)), df.so_hour.clip(0, 16).values]
bands = [0.15, 0.3, 0.5, 0.7, 0.9, 1.01]
# ---- pseudo-censoring on training-period uncensored days (uses only observable data)
rng0 = np.random.default_rng(500 + seed)
pc_days = np.where(trp.values & (s > 0))[0]
cut = rng0.choice(df.so_hour.values[cens & ok], len(pc_days))
H = df[hc].values[pc_days]; obs = np.where(np.arange(16)[None, :] < cut[:, None], H, 0).sum(1)
sh_p = cb[pc_days, cut]; okp = (sh_p >= 0.15) & (obs > 0)
rec_p = np.maximum(obs / np.where(okp, sh_p, 1), obs); act_p = s[pc_days]
logr = np.log(np.maximum(act_p, 1e-3) / np.maximum(rec_p, 1e-3))
bp = np.digitize(sh_p, bands) - 1
E = {}; BIAS = {}
for b in range(len(bands) - 1):
    i = okp & (bp == b)
    E[b] = logr[i]; BIAS[b] = act_p[i].sum() / max(rec_p[i].sum(), 1e-9)
    print(f"band {bands[b]}-{bands[b+1]}: n={i.sum()} bias={BIAS[b]:.3f} sd(log)={np.std(logr[i]):.3f}", flush=True)
bd = np.clip(np.digitize(share, bands) - 1, 0, len(bands) - 2)

def u2_setup(Umask):
    base = np.where(Umask, np.nan, df.recovered.fillna(df.sales).values)
    m = pd.Series(base).groupby(g).transform(lambda x: x.shift(1).rolling(28, min_periods=3).mean())
    m = np.maximum(m.fillna(pd.Series(base).groupby(g).transform("mean")).fillna(0.5).values, 0.05)
    r = 3.0; p = r / (r + m); Fs = nbinom.cdf(np.floor(s), r, p)
    rng = np.random.default_rng(100 + seed)
    def draw():
        u = Fs + rng.uniform(size=len(s)) * (1 - Fs)
        return np.maximum(nbinom.ppf(np.minimum(u, 1 - 1e-12), r, p), np.floor(s) + 1)
    EU = np.mean([draw() for _ in range(20)], axis=0)
    return draw, EU

start = df.dt.min() + pd.Timedelta(days=28)
tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values; te = (df.dt >= fp.SPLIT).values
d_te = df.demand.values[te]
def fit_w(X_tr, y_tr, w_tr, X_te, tau):
    a = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    b = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / a; init = np.quantile(yn, tau)
    prm = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
               feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    bst = lgb.train(prm, lgb.Dataset(X_tr, yn, weight=w_tr, init_score=np.full(len(yn), init)), num_boost_round=400)
    return np.maximum((bst.predict(X_te) + init) * b, 0)

rows = []; QS = {"series": g[te]}
rec = df.recovered.values
for meth in os.environ.get("METHODS", "R0_point,R1_MI,R2_biascorr,R3_thresh30").split(","):
    U = cens & ~ok
    rec_m = rec.copy()
    if meth == "R3_thresh30":
        U = cens & (~ok | (share < 0.30))
    draw, EU = u2_setup(U)
    hist = np.where(U, EU, np.where(np.isfinite(rec_m), rec_m, s))
    if meth == "R2_biascorr":
        fac = np.array([BIAS[b] for b in bd]); rec_m = np.where(cens & ok, np.maximum(rec * fac, s), rec)
    df["hist"] = hist if meth != "R2_biascorr" else np.where(U, EU, np.where(np.isfinite(rec_m), rec_m, s))
    F = fp.make_features(df, "hist")
    keep = tr & (~cens | (ok & ~U)); iu = np.where(tr & U)[0]
    rc = tr & cens & ok & ~U
    if meth in ("R1_MI", "R1c_MI_meanpres"):
        ik = np.where(keep & ~rc)[0]; ir = np.where(rc)[0]
        Xs, ys, ws = [F.iloc[ik]], [rec_m[ik]], [np.ones(len(ik))]
        rng = np.random.default_rng(300 + seed)
        for k in range(5):
            e = np.array([E[b][rng.integers(len(E[b]))] if len(E[b]) else 0.0 for b in bd[ir]])
            if meth == "R1c_MI_meanpres":
                e = e - np.array([np.log(np.mean(np.exp(E[b]))) if len(E[b]) else 0.0 for b in bd[ir]])
            Xs.append(F.iloc[ir]); ys.append(np.maximum(rec[ir] * np.exp(e), s[ir])); ws.append(np.full(len(ir), 0.2))
    else:
        ik = np.where(keep)[0]; Xs, ys, ws = [F.iloc[ik]], [rec_m[ik]], [np.ones(len(ik))]
    for k in range(5):
        Xs.append(F.iloc[iu]); ys.append(draw()[iu]); ws.append(np.full(len(iu), 0.2))
    Xtr = pd.concat(Xs); ytr = np.concatenate(ys); wtr = np.concatenate(ws)
    Ute = (cens & ~ok)[te]; Cte = cens[te]; early = (cens & ok & (share < 0.5))[te]
    for tau in TAUS:
        q = fit_w(Xtr, ytr, wtr, F[te], tau)
        cost = tau * np.maximum(d_te - q, 0) + (1 - tau) * np.maximum(q - d_te, 0)
        rows.append(dict(seed=seed, tau=tau, method=meth, cost=cost.mean(), csl=(d_te <= q).mean(), mean_q=q.mean(),
                         cost_Uday=cost[Ute].mean(), cost_recday=cost[Cte & ~Ute].mean(), cost_early_rec=cost[early].mean(),
                         cost_unc=cost[~Cte].mean()))
        QS[f"{meth}_{tau}"] = cost; print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False); pd.DataFrame(QS).to_parquet(out + ".rows.parquet")
