"""Compare new review runs (results/review/<run>.rows.parquet) with the main-table methods on the same panel
(results/maintable/<panel>.rows.parquet + tkflog/), or within a variant run. Pooled mean true cost, % vs reference,
series-level Wilcoxon (series-mean daily cost), Holm over tau within each comparison. Usage: compare_runs.py <run> <maintable panel or ->"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
M = _ROOT + "/results/maintable/"; O = _ROOT + "/results/review/"
run, base = sys.argv[1], sys.argv[2]
r = pd.read_parquet(O + run + ".rows.parquet"); rq = pd.read_parquet(O + run + ".q.parquet")
if base != "-":
    a = pd.read_parquet(M + base + ".rows.parquet"); b = pd.read_parquet(M + "tkflog/" + base + ".rows.parquet")
    aq = pd.read_parquet(M + base + ".q.parquet")
    assert (a.series.values == r.series.values).all() and np.allclose(aq.demand.values, rq.demand.values), "panel mismatch"
    for c in list(a.columns) + list(b.columns):
        if c not in r: r[c] = (a[c] if c in a else b[c]).values
taus = sorted({float(c.rsplit("_", 1)[1]) for c in r.columns if c.count("_") == 1 and c.split("_")[0] not in ("U", "cens", "series")})
meths = sorted({c.rsplit("_", 1)[0] for c in r.columns if c.rsplit("_", 1)[-1] in map(str, taus)})
tab = pd.DataFrame({m: [r[f"{m}_{t}"].mean() if f"{m}_{t}" in r else np.nan for t in taus] for m in meths}, index=taus).T
print(tab.round(4).to_string())
refs = [x for x in ["U2", "TKFlog", "U0"] if x in meths]
out = []
for ref in refs:
    for m in meths:
        if m == ref: continue
        res = []
        for t in taus:
            if f"{m}_{t}" not in r or f"{ref}_{t}" not in r: continue
            sm = r.groupby("series")[[f"{m}_{t}", f"{ref}_{t}"]].mean(); d = sm.iloc[:, 0] - sm.iloc[:, 1]
            res.append(dict(run=run, ref=ref, method=m, tau=t, pct=100 * (r[f"{m}_{t}"].mean() / r[f"{ref}_{t}"].mean() - 1),
                            share_better=(d < 0).mean(), p=wilcoxon(sm.iloc[:, 0], sm.iloc[:, 1]).pvalue if (d != 0).any() else 1.0))
        if res:
            for x, q in zip(res, multipletests([x["p"] for x in res], method="holm")[1]): x["p_holm"] = q
            out += res
o = pd.DataFrame(out); o.to_csv(O + f"cmp_{run}.csv", index=False)
tab.to_csv(O + f"tab_{run}.csv")
for ref in refs:
    print("vs", ref); print(o[o.ref == ref].pivot(index="method", columns="tau", values="pct").round(1).to_string())
    print(o[o.ref == ref].pivot(index="method", columns="tau", values="p_holm").map(lambda v: "*" if v < 0.05 else "ns").to_string())
