"""Real-data check of the level anchor used to impute UNRECOVERABLE stockout days (FreshRetailNet subset).

Real data have no true demand on censored days, so we create days whose truth we know and make them
look like opening stockouts (pseudo-unrecoverable days), then ask each method to fill them in.

Two pseudo-targets with opposite selection biases:
  A  real UNCENSORED days      -> truth = actual daily sales            (biased to low-demand days)
  B  real LATE-stockout days   -> truth ~ intraday-recovered demand     (biased to high-demand days;
     (so_hour >= 12, i.e. after 18:00, recovery reliable)                 truth itself is a mild lower bound)
Pseudo-censoring: pick 8% of eligible days; cutoff hour c drawn from the empirical so_hour
distribution of real unrecoverable days; observed sales = sum of hours < c (B: of the hours actually
sold); day marked censored with rec_ok = 0.
All real censored days stay as they are (recoverable -> recovered, real unrecoverable -> imputed by
the same method), so the level estimate faces real censoring.

Anchors for m: 28-day trailing mean, expanding mean, uncensored-only expanding mean, EM (28 / expanding).
Distribution for E[D | D > s]: Gamma with shape k (continuous analogue of NB r=3); k in {1, 3, 10, mom}.
Output: per method & target type: sum(fill)/sum(truth), median APE, share fill >= truth, MAE."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os
import numpy as np, pandas as pd
from scipy.special import gammaincc
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp

seed = int(sys.argv[1]); out = sys.argv[2]
FRAC = float(os.environ.get("FRAC", "0.08"))
rng = np.random.default_rng(seed)
df = fp.recover(pd.read_parquet(_ROOT + "/data/frn_sub.parquet")).sort_values(["series", "dt"]).reset_index(drop=True)
hcols = [f"h{h}" for h in range(16)]
cens = df.censored.values == 1; Ureal = cens & (df.rec_ok.values == 0)
c_dist = df.so_hour[Ureal].value_counts(normalize=True).sort_index()

# ---- pseudo-censoring
eligA = (~cens) & (df.sales.values > 0)
eligB = cens & (df.rec_ok.values == 1) & (df.so_hour.values >= 12)
pick = np.zeros(len(df), int)  # 1 = A, 2 = B
pick[eligA & (rng.uniform(size=len(df)) < FRAC)] = 1
pick[eligB & (rng.uniform(size=len(df)) < FRAC)] = 2
P = pick > 0
truth = np.where(pick == 1, df.sales.values, np.where(pick == 2, df.recovered.values, np.nan))
c = rng.choice(c_dist.index.values, size=len(df), p=c_dist.values)
H = df[hcols].values
obs = np.where(np.arange(16)[None, :] < c[:, None], H, 0).sum(1)
sales = np.where(P, obs, df.sales.values)
censored = np.where(P, 1, df.censored.values)
U = Ureal | P                                     # all days the method must impute
base = np.where(U, np.nan, df.recovered.fillna(df.sales).values)   # recovered or uncensored sales
print(f"pseudo A {int((pick==1).sum())}  B {int((pick==2).sum())}  real unrec {int(Ureal.sum())}  "
      f"truth mean A {np.nanmean(truth[pick==1]):.2f} B {np.nanmean(truth[pick==2]):.2f}  "
      f"obs mean on pseudo {sales[P].mean():.2f}", flush=True)

g = df.series.values
def level(x, kind):
    s = pd.Series(x).groupby(g)
    if kind == "exp":
        lv = s.transform(lambda z: z.shift(1).expanding(min_periods=3).mean())
    else:
        lv = s.transform(lambda z: z.shift(1).rolling(28, min_periods=3).mean())
    return np.maximum(lv.fillna(pd.Series(x).groupby(g).transform("mean")).fillna(0.5).values, 0.05)

def cond_mean_gamma(m, s, k):
    th = m / k
    num = gammaincc(k + 1, s / th); den = np.maximum(gammaincc(k, s / th), 1e-12)
    return np.maximum(m * num / den, s)

# per-series shape by method of moments on uncensored days (clipped)
unc = pd.DataFrame(dict(g=g, x=np.where(~cens & ~P, df.sales.values, np.nan)))
mo = unc.groupby("g").x.agg(["mean", "var"])
k_mom = (mo["mean"] ** 2 / mo["var"].replace(0, np.nan)).clip(0.5, 20).fillna(3).reindex(g).values

rows = []
def record(name, fill):
    for t, lab in [(1, "A_uncensored"), (2, "B_late_stockout")]:
        i = pick == t; f = fill[i]; y = truth[i]
        rows.append(dict(seed=seed, method=name, target=lab, n=int(i.sum()), ratio=f.sum() / y.sum(),
                         mdape=np.median(np.abs(f - y) / np.maximum(y, 0.1)), mae=np.mean(np.abs(f - y)),
                         share_over=np.mean(f >= y)))
        print(rows[-1], flush=True)

record("sales_as_is", sales)
for kind in ["28", "exp"]:
    record(f"mean_{kind}_only", level(base, kind))           # plain level, no conditioning on sales
uncx = np.where((censored == 0), sales, np.nan)
for kshape in ["1", "3", "10", "mom"]:
    K = k_mom if kshape == "mom" else float(kshape)
    for kind in ["28", "exp"]:
        m = level(base, kind)
        record(f"cond_{kind}_k{kshape}", cond_mean_gamma(m, sales, K))
        # EM
        filled = np.where(U, np.nan, base)
        m = level(filled, kind)
        for it in range(20):
            filled = np.where(U, cond_mean_gamma(m, sales, K), base)
            m_new = level(filled, kind)
            d = np.max(np.abs(m_new - m)); m = m_new
            if d < 1e-3:
                break
        print(f"EM {kind} k{kshape} iters {it+1} last change {d:.4f}", flush=True)
        record(f"EM_{kind}_k{kshape}", filled)
    if kshape == "3":
        m = level(uncx, "exp")
        record("cond_uncOnly_k3", cond_mean_gamma(m, sales, 3.0))
pd.DataFrame(rows).to_csv(out, index=False)
