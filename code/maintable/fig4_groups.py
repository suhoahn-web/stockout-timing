"""Figure 4 support: real data, cost change of U2 (28-day conditional imputation) vs U0 (recovery only), and of U2 vs
TKF, by the series' share of opening (unrecoverable) stockout days: <5%, 5-15%, 15-30%, >30% (share over the training
period, i.e. days before the test split, as in the paper's Fig. 3 and code/weak/real_bins_run.py; 48 series above 30%).
Two oppositely biased criteria (unc: favours low forecasts; late: favours high forecasts) + lower bound lb.
Series-level Wilcoxon signed-rank test per group, Holm-adjusted over the 4 groups within each (criterion, tau, pair)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
R = _ROOT + "/results/maintable/"
df = fp.recover(pd.read_parquet(_ROOT + "/data/frn_sub.parquet"))
U = (df.censored == 1) & (df.rec_ok == 0)
pre = df.dt < fp.SPLIT  # training period only: known before forecasting
ush = U[pre].groupby(df.series[pre]).mean()
grp = pd.cut(ush, [-1e-9, 0.05, 0.15, 0.30, 1.0], labels=["<5%", "5-15%", "15-30%", ">30%"])
rows = pd.read_parquet(R + "real.rows.parquet")
out = []
for tau in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
    for A, B in [("U0", "U2"), ("TKF", "U2")]:
        for crit in ["unc", "late", "lb"]:
            a, b = f"{A}_{tau}_{crit}", f"{B}_{tau}_{crit}"
            if a not in rows or b not in rows: continue
            sums = rows.groupby("series")[[a, b]].sum(min_count=1); cnt = rows.groupby("series")[a].count()
            res = []
            for gname in grp.cat.categories:
                ids = grp.index[grp == gname]; s = sums.reindex(ids).dropna(); c = cnt.reindex(s.index)
                s = s[c > 0]; c = c[c > 0]
                ma, mb = s[a] / c, s[b] / c; d = mb - ma
                p = wilcoxon(mb, ma).pvalue if (d != 0).sum() > 0 else 1.0
                res.append(dict(tau=tau, A=A, B=B, crit=crit, group=gname, n_series=len(s),
                                rel_change=100 * (s[b].sum() / s[a].sum() - 1), share_B_better=(d < 0).mean(), p=p))
            ph = multipletests([r["p"] for r in res], method="holm")[1]
            for r, q in zip(res, ph): r["p_holm"] = q
            out += res
o = pd.DataFrame(out); o.to_csv(R + os.environ.get("OUT_NAME", "fig3_groups_train.csv"), index=False)
o["rel_change"] = o.rel_change.round(1); o["share_B_better"] = o.share_B_better.round(2)
print(o.to_string(index=False))
