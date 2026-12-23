import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
B = sys.argv[1]; T = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
n = pd.read_parquet(B + "/pred/ZS_rec.parquet", columns=["series"]).series.astype(str).value_counts()
rows = []
for g in ["ZS", "FT"]:
    d = pd.read_csv(B + f"/out/per_series_tau_{g}.csv", dtype={"series": str}).set_index("series")
    w = n.reindex(d.index).values.astype(float); assert not np.isnan(w).any()
    rng = np.random.default_rng(0); idx = rng.integers(0, len(d), (2000, len(d)))
    for t in T:
        a, b = d[f"{g}_rec_{t}"].values, d[f"{g}_imp28_{t}"].values
        rel = (w @ b) / (w @ a) - 1
        bs = (w[idx] * b[idx]).sum(1) / (w[idx] * a[idx]).sum(1) - 1
        rows.append(dict(pair=f"{g}_rec->{g}_imp28", tau=t, n_series=len(d), share_imp28_cheaper=(b < a).mean(),
                         share_ties=(b == a).mean(), wilcoxon_p=wilcoxon(b, a, zero_method="wilcox").pvalue,
                         pooled_rel_change=rel, ci95_lo=np.percentile(bs, 2.5), ci95_hi=np.percentile(bs, 97.5)))
S = pd.DataFrame(rows); S.to_csv(B + "/out/wilcoxon_tau.csv", index=False); print(S.to_string())
