"""Real data: overall series-level Wilcoxon for key pairs on each biased criterion (unc, late, lb)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = _ROOT + "/results/maintable/"
rows = pd.read_parquet(R + "real.rows.parquet"); out = []
for tau in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    for A, B in [("U0", "U2"), ("TKF", "U2"), ("M4", "U2"), ("M1", "U2"), ("KF", "TKF"), ("M4", "TKF")]:
        for crit in ["unc", "late", "lb"]:
            a, b = f"{A}_{tau}_{crit}", f"{B}_{tau}_{crit}"
            g = rows.groupby("series"); s = g[[a, b]].sum(min_count=1); c = g[a].count()
            k = c > 0; s, c = s[k], c[k]; ma, mb = s[a] / c, s[b] / c; d = mb - ma
            out.append(dict(tau=tau, A=A, B=B, crit=crit, n=len(s), rel_change=100 * (s[b].sum() / s[a].sum() - 1),
                            share_B_better=(d < 0).mean(), p=wilcoxon(mb, ma).pvalue if (d != 0).any() else 1.0))
o = pd.DataFrame(out); o.to_csv(R + "real_pairs.csv", index=False)
o["rel_change"] = o.rel_change.round(1); o["share_B_better"] = o.share_B_better.round(2)
print(o[o.tau.isin([0.5, 0.8, 0.9, 0.95])].to_string(index=False))
