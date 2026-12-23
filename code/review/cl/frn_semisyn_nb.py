"""RECONSTRUCTED copy (review, 2026-12-11): code/frn/closed_loop.py sets SAVE_SHAPE=1 and reads the drawn intraday
shape columns s0..s15, but the saved frn_semisyn_nb.py has no SAVE_SHAPE switch. This copy adds it (shape columns only;
no random draw changes). Verified by re-running closed_loop ORA and comparing with results/cl_s0.csv.
Bias-free semi-synthetic design (v2).
Truth is DRAWN, not recovered day by day:
  mu_{s,t} = centered 15-day rolling mean of the pseudo-demand (smooth level) x series day-of-week factor,
  D_{s,t} ~ NegBin(mean mu, shape r=3)   (fresh draws: no day's truth equals a recovered value)
  intraday shape = a randomly chosen REAL uncensored day of the same series (sales>0)
Censoring by the same legacy stocking rule. Evaluation on ALL test days against the drawn truth,
so there is no selection on uncensored days. Recovery (M3a/M5) only knows the series AVERAGE
profile, so its error is realistic (real day-to-day shape variation)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))))  # package root
import sys, os
import numpy as np
import pandas as pd
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp
from frn_semisyn2 import m5_fit

hcols = [f"h{h}" for h in range(16)]
TAUS = [float(x) for x in os.environ.get("TAUS", "0.9").split(",")]


STOCK_MIN = float(os.environ.get('STOCK_MIN', '0'))
STOCK_ABS = float(os.environ.get('STOCK_ABS', '0'))


def build(df, seed):
    rng = np.random.default_rng(seed)
    df = fp.recover(df)
    P = pd.Series(np.where(df.censored == 1, df.recovered, df.sales), index=df.index)
    P = P.fillna(P.groupby(df.series).transform("median")).fillna(0)
    lvl = P.groupby(df.series).transform(lambda x: x.rolling(15, center=True, min_periods=1).mean())
    dow = df.dt.dt.dayofweek
    f = (P / lvl.replace(0, np.nan)).groupby([df.series, dow]).transform("mean").fillna(1).clip(0.3, 3)
    mu = np.maximum((lvl * f).values, 0.05)
    r = 3.0
    if os.environ.get("DIST") == "pln":  # Poisson-lognormal with 20% structural zeros
        z = rng.normal(-0.18, 0.6, len(mu))
        D = rng.poisson(mu / 0.8 * np.exp(z)).astype(float) * (rng.uniform(size=len(mu)) > 0.2)
    else:
        D = rng.negative_binomial(r, r / (r + mu)).astype(float)
    own = df[hcols].values; tot = own.sum(1)
    okday = (df.censored.values == 0) & (tot > 0)
    shape = np.empty_like(own, dtype=float)
    for s, idx in df.groupby("series").indices.items():
        good = idx[okday[idx]]
        if len(good) == 0:
            shape[idx] = 1 / 16; continue
        pick = rng.choice(good, len(idx))
        shape[idx] = own[pick] / tot[pick][:, None]
    out = df[["series", "dt"] + [c for c in df.columns if c not in hcols + ["series", "dt", "recovered", "rec_ok"]]].copy()
    out["demand"] = D
    sales = np.zeros(len(out)); stock = np.zeros(len(out))
    saf = dict(zip(out.series.unique(), rng.uniform(0, 1.2, out.series.nunique())))
    for s, idx in out.groupby("series").indices.items():
        d = D[idx]; sl = np.zeros(len(idx)); st = np.zeros(len(idx))
        for i in range(len(idx)):
            base = sl[max(0, i - 28):i].mean() if i >= 7 else d[:7].mean()
            st[i] = max(np.round(base * (1 + saf[s]), 1), STOCK_MIN * (sl[max(0, i - 90):i].mean() if i >= 7 else d[:7].mean()) + STOCK_ABS)
            sl[i] = min(d[i], st[i])
        sales[idx] = sl; stock[idx] = st
    cens = (D > stock + 1e-9).astype(int)
    cum = np.cumsum(shape * D[:, None], 1)
    so = np.where(cens == 1, (cum >= stock[:, None] - 1e-9).argmax(1), 16)
    hourly = np.diff(np.concatenate([np.zeros((len(out), 1)), np.minimum(cum, stock[:, None])], 1), axis=1)
    for j, c in enumerate(hcols):
        out[c] = hourly[:, j]
    out["sales"] = sales; out["censored"] = cens; out["so_hour"] = so
    if os.environ.get("SAVE_SHAPE"):
        for j in range(16):
            out[f"s{j}"] = shape[:, j]
    return out


def main(path, seed, out):
    df = build(pd.read_parquet(path), seed)
    print("censoring rate:", df.censored.mean().round(3), flush=True)
    df = fp.recover(df)
    F = {k: fp.make_features(df, k) for k in ["sales", "recovered", "demand"]}
    start = df.dt.min() + pd.Timedelta(days=28)
    tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values
    te = (df.dt >= fp.SPLIT).values
    d_te = df.demand.values[te]
    rows = []; QS = {"series": df.series.values[te]}
    for tau in TAUS:
        runs = {
            "ORA_oracle": (F["demand"], df.demand.values, tr, None, False),
            "M1_naive": (F["sales"], df.sales.values, tr, None, False),
            "M3a_recover": (F["recovered"], df.recovered.values, tr & (df.rec_ok.values == 1), None, False),
            "M4_censored": (F["sales"], df.sales.values, tr, df.censored.values, True),
            "M5": None,
        }
        for name, spec in runs.items():
            if spec is None:
                q = m5_fit(df, F["recovered"], tr, te, tau)
            else:
                X, y, m, c, cu = spec
                q = fp.fit_predict(X[m], y[m], X[te], tau, None if c is None else c[m], cu)
            cost = tau * np.maximum(d_te - q, 0) + (1 - tau) * np.maximum(q - d_te, 0)
            rows.append(dict(seed=seed, method=name, tau=tau, cost=cost.mean(), csl=(d_te <= q).mean(), mean_q=q.mean()))
            QS[f"{name}_{tau}"] = cost
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False); pd.DataFrame(QS).to_parquet(out + ".rows.parquet")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
