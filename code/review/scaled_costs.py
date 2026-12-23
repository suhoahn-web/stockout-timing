"""Review 1-3: scale-free summaries of the main-table costs (calib s0/s1, NB s0).
(a) scaled pinball: series mean daily cost / series scale (mean training-period sales on non-stockout days; the scale a
    forecaster can compute; Hyndman & Koehler 2006 style), averaged over series;
(b) geometric mean over series of the relative cost vs TKFlog (Davydenko & Fildes 2013 style AvgRel);
(c) U2 vs TKFlog by quartile of series scale (pooled mean cost, series-level Wilcoxon, Holm within tau).
Needs results/review/gate_<panel>_s<seed>.csv (written by hybrid_rule.py)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
M = _ROOT + "/results/maintable/"; O = _ROOT + "/results/review/"
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
outa, outc = [], []
for p, s in [("calib", 0), ("calib", 1), ("nb", 0)]:
    f = f"{p}_s{s}"
    a = pd.read_parquet(M + f + ".rows.parquet"); b = pd.read_parquet(M + "tkflog/" + f + ".rows.parquet")
    for c in b.columns:
        if c not in a: a[c] = b[c].values
    sc = pd.read_csv(O + f"gate_{p}_s{s}.csv", index_col=0)["scale"]
    meths = sorted({c.rsplit("_", 1)[0] for c in a.columns if c.endswith("_0.9")})
    for tau in TAUS:
        sm = a.groupby("series")[[f"{m}_{tau}" for m in meths if f"{m}_{tau}" in a]].mean()
        scl = np.maximum(sc.reindex(sm.index).values, 0.05)
        for m in meths:
            col = f"{m}_{tau}"
            if col not in sm: continue
            rel = (sm[col] / sm[f"TKFlog_{tau}"]).replace([np.inf, 0], np.nan).dropna()
            outa.append(dict(panel=f, tau=tau, method=m, pooled=a[col].mean(), scaled=(sm[col] / scl).mean(),
                             gm_rel_TKFlog=np.exp(np.log(rel).mean()), med_rel_TKFlog=rel.median()))
        q = pd.qcut(sc.reindex(sm.index), 4, labels=["Q1 small", "Q2", "Q3", "Q4 large"])
        res = []
        for lab in q.cat.categories:
            ids = q.index[q == lab]; x = sm.loc[ids]; rows = a[a.series.isin(ids)]
            d = x[f"U2_{tau}"] - x[f"TKFlog_{tau}"]
            res.append(dict(panel=f, tau=tau, size_quartile=lab, n=len(ids), mean_scale=sc.reindex(ids).mean(),
                            pct_U2_vs_TKFlog=100 * (rows[f"U2_{tau}"].mean() / rows[f"TKFlog_{tau}"].mean() - 1),
                            share_U2_better=(d < 0).mean(), p=wilcoxon(x[f"U2_{tau}"], x[f"TKFlog_{tau}"]).pvalue,
                            share_of_total_TKFlog_cost=rows[f"TKFlog_{tau}"].sum() / a[f"TKFlog_{tau}"].sum()))
        for r, ph in zip(res, multipletests([r["p"] for r in res], method="holm")[1]): r["p_holm"] = ph
        outc += res
A = pd.DataFrame(outa); A.to_csv(O + "scaled_costs.csv", index=False)
C = pd.DataFrame(outc); C.to_csv(O + "size_quartiles_U2_vs_TKFlog.csv", index=False)
pd.set_option("display.width", 250)
for f, g in A.groupby("panel"):
    print("==", f); print(g.pivot(index="method", columns="tau", values="scaled").round(3).to_string())
    print(g.pivot(index="method", columns="tau", values="gm_rel_TKFlog").round(3).to_string())
print(C.round(3).to_string(index=False))
