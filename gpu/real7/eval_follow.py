"""Generic evaluation for the follow-up blocks.
python eval_follow.py <panel> <pred_dir> <out_dir> --mode {calib,real} [--pairs A:B,C:D] [--ens NAME=prefix] [--title T]
calib: truth = true demand on every test day; costs by day type (U / recoverable censored 'rec' / uncensored 'unc').
real : unc = sales on uncensored days; late = recovered on censored rec_ok so_hour>=12 days; lb = tau*max(sales-q,0) on censored.
Every number also by series U-share bucket (<=5%, 5-15%, 15-30%, >30%). Taus present in all predictions only.
--ens: average the quantiles of all pred files whose name starts with prefix into a model NAME (block B).
Models with fewer series (subset runs) are compared on their common rows; Wilcoxon pairs use common series.
"""
import argparse, os, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("panel"); ap.add_argument("pred_dir"); ap.add_argument("out_dir")
ap.add_argument("--mode", default="calib"); ap.add_argument("--pairs", default=""); ap.add_argument("--ens", default="")
ap.add_argument("--title", default="follow-up"); ap.add_argument("--only", default=""); ap.add_argument("--rand_n", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
SPLIT = pd.Timestamp("2025-04-15")
P = pd.read_parquet(a.panel); P["series"] = P.series.astype(str)
ush = P.groupby("series").U.mean()
bucket = pd.cut(ush, [-1e-9, 0.05, 0.15, 0.30, 1.0], labels=["<5%", "5-15%", "15-30%", ">30%"], right=True)
T = P[P.dt >= SPLIT].copy(); T["bucket"] = bucket.reindex(T.series).values
RAND = set(np.random.default_rng(0).choice(np.sort(T.series.unique()), a.rand_n, replace=False)) if a.rand_n else set()

def isq(c):
    try: float(c); return True
    except ValueError: return False
preds = {}
for f in sorted(glob.glob(os.path.join(a.pred_dir, "*.parquet"))):
    n = os.path.basename(f)[:-8]
    if a.only and n not in a.only.split(","):
        if not (a.ens and any(n.startswith(e.split("=")[1]) for e in a.ens.split(","))): continue
    x = pd.read_parquet(f); x = x[["series", "dt"] + [c for c in x.columns if isq(c)]]
    preds[n] = x.assign(series=x.series.astype(str))
for e in [e for e in a.ens.split(",") if e]:
    nm, pre = e.split("="); mem = [k for k in list(preds) if k.startswith(pre)]
    if not mem: continue
    cat = pd.concat([preds.pop(k) for k in mem]); qc = [c for c in cat.columns if c not in ("series", "dt")]
    preds[nm] = cat.groupby(["series", "dt"], as_index=False)[qc].mean(); print(nm, "= mean of", len(mem), "draws", flush=True)
taus = sorted({float(c) for c in set.intersection(*[set(p.columns) for p in preds.values()]) if c not in ("series", "dt")} & {0.8, 0.9, 0.95})

if a.mode == "calib":
    kinds = {"U": T.U.values == 1, "rec": (T.censored.values == 1) & (T.rec_ok.values == 1), "unc": T.censored.values == 0,
             "all": np.ones(len(T), bool)}
else:
    kinds = {"unc": T.censored.values == 0, "late": (T.censored.values == 1) & (T.rec_ok.values == 1) & (T.so_hour.values >= 12),
             "lb": T.censored.values == 1}
for k, v in kinds.items(): T["k_" + k] = v

rows, per = [], {}
for n, p in preds.items():
    m = T.merge(p, on=["series", "dt"], how="inner"); assert len(m) == len(p), (n, len(m), len(p))
    for t in taus:
        q = np.clip(m[str(t)].values, 0, None)
        if a.mode == "calib":
            y = m.demand.values; costs = {k: t * np.maximum(y - q, 0) + (1 - t) * np.maximum(q - y, 0) for k in kinds}
            hits = {k: y <= q for k in kinds}
        else:
            s, rc = m.sales.values, m.recovered.values
            costs = {"unc": t * np.maximum(s - q, 0) + (1 - t) * np.maximum(q - s, 0),
                     "late": t * np.maximum(rc - q, 0) + (1 - t) * np.maximum(q - rc, 0), "lb": t * np.maximum(s - q, 0)}
            hits = {"unc": s <= q, "late": rc <= q}
        for b in ["all"] + (["rand%d" % a.rand_n] if a.rand_n else []) + list(bucket.cat.categories):
            sel = np.ones(len(m), bool) if b == "all" else m.series.isin(RAND).values if b.startswith("rand") else (m.bucket.values == b)
            r = dict(model=n, tau=t, bucket=b, n_series=m.series[sel].nunique())
            for k in kinds:
                kk = sel & m["k_" + k].values
                r[f"{k}_cost"] = costs[k][kk].mean() if kk.any() else np.nan
                if k in hits: r[f"{k}_svc"] = hits[k][kk].mean() if kk.any() else np.nan
            r["mean_q"] = q[sel].mean(); r["mean_q_U"] = q[sel & (m.U.values == 1)].mean()
            rows.append(r)
        if t == 0.9:
            for k in kinds:
                kk = m["k_" + k].values
                per[(n, k)] = pd.Series(costs[k][kk], index=m.series.values[kk]).groupby(level=0).mean()
S = pd.DataFrame(rows)
ps = pd.DataFrame({f"{k}_{n}": v for (n, k), v in per.items()}); ps.index.name = "series"
ps["U_share"] = ush.reindex(ps.index); ps["bucket"] = bucket.reindex(ps.index); ps.to_csv(os.path.join(a.out_dir, "per_series_tau09.csv"))
tests = []
for pr in [x for x in a.pairs.split(",") if x]:
    A, B = pr.split(":")
    if A not in preds or B not in preds: continue
    for k in kinds:
        for scope in ["all", ">30%"] + (["rand"] if a.rand_n else []):
            x = pd.concat([per[(A, k)], per[(B, k)]], axis=1, keys=["a", "b"]).dropna()
            if scope == "rand": x = x[x.index.isin(RAND)]
            elif scope != "all": x = x[bucket.reindex(x.index).values == scope]
            if len(x) < 5: continue
            dd = x.a - x.b; pv = wilcoxon(x.a, x.b).pvalue if (dd != 0).any() else 1.0
            tests.append(dict(pair=f"{A} vs {B}", kind=k, scope=scope, n_series=len(x), mean_a=x.a.mean(), mean_b=x.b.mean(),
                              share_a_lower=(x.a < x.b).mean(), p=f"{pv:.3g}"))
md = lambda df: df.to_markdown(floatfmt=".4f", index=False) if len(df) else "(none)"
s9 = S[S.tau == 0.9]
out = [f"# {a.title}\n", f"Mode {a.mode}; taus {taus}; models {list(preds)}; series per bucket {bucket.value_counts().sort_index().to_dict()}\n",
       "## tau 0.9, all series\n", md(s9[s9.bucket == "all"].drop(columns=["tau", "bucket"])),
       "\n## tau 0.9, random subset\n", md(s9[s9.bucket.astype(str).str.startswith("rand")].drop(columns=["tau"])),
       "\n## tau 0.9 by U-share bucket\n", md(s9[s9.bucket != "all"].drop(columns=["tau"]).sort_values(["bucket", "model"])),
       "\n## All taus, all series\n", md(S[S.bucket == "all"].drop(columns=["bucket"])),
       "\n## Paired Wilcoxon over series, tau 0.9\n", md(pd.DataFrame(tests)),
       "\n## All taus by bucket\n", md(S[S.bucket != "all"].sort_values(["bucket", "model", "tau"]))]
open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(out)); print("\n".join(out[:8]))
