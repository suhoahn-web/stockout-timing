"""Compare Chronos-2 zero-shot outputs with the LightGBM methods on the same semi-synthetic truth.
Usage: python eval_chronos.py semisyn_nb_s0.parquet semisyn_nb_s0_lgbm_costs.parquet out_zs_dir
"""
import sys, glob, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

panel = pd.read_parquet(sys.argv[1]); panel["series"] = panel.series.astype(str)
lg = pd.read_parquet(sys.argv[2]); lg["series"] = lg.series.astype(str)
tau = 0.9
truth = panel[["series", "dt", "demand"]]
tab = lg[["series", "dt"] + [c for c in lg.columns if c.endswith("_0.9")]].copy()
tab.columns = [c.replace("_0.9", "") for c in tab.columns]
for f in sorted(glob.glob(os.path.join(sys.argv[3], "CZ_*.parquet"))):
    v = os.path.basename(f)[:-8]
    p = pd.read_parquet(f)
    p = p.rename(columns={c: "dt" for c in p.columns if c in ("timestamp", "date")})
    p = p.rename(columns={c: "id" for c in p.columns if c in ("item_id", "unique_id")})
    if "id" in p.columns: p = p.rename(columns={"id": "series"})
    p["series"] = p.series.astype(str); p["dt"] = pd.to_datetime(p.dt)
    qcol = [c for c in p.columns if str(c) in ("0.9", "q0.9")][0]
    m = p[["series", "dt", qcol]].merge(truth, on=["series", "dt"])
    q = np.maximum(m[qcol].values, 0); d = m.demand.values
    m[v] = tau * np.maximum(d - q, 0) + (1 - tau) * np.maximum(q - d, 0)
    tab = tab.merge(m[["series", "dt", v]], on=["series", "dt"], how="left")
g = tab.drop(columns="dt").groupby("series").mean().dropna()
meth = [c for c in g.columns if c != "ORA_oracle"]
print("n series", len(g))
print("pooled cost increase vs LightGBM oracle (%):")
print((g[meth].mean() / g.ORA_oracle.mean() - 1).mul(100).round(1).to_string())
print("median series cost/oracle:")
print(g[meth].div(g.ORA_oracle, axis=0).median().round(3).to_string())
for a, b in [("CZ_rec", "CZ_naive"), ("CZ_cov", "CZ_naive"), ("CZ_rec", "M3a_recover"), ("CZ_naive", "M1_naive")]:
    if a in g and b in g:
        print(f"{a} vs {b}: better in {(g[a] < g[b]).mean()*100:.1f}% series, p={wilcoxon(g[a], g[b]).pvalue:.2g}")
