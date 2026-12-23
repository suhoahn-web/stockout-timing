"""Do the real-data proxy metrics rank TKF / M4 / U2 correctly?  On the calibrated semi-synthetic panel (main_table.py
calib_s0 forecasts, row-aligned with calib_bins.q.parquet: same series/demand), compare TRUE cost over all days with the
two proxies used on real data (uncensored days vs sales; late stockouts vs recovered).  Also apply the all-days
service-level estimator of overforecast_decomp.py to the real-data forecasts in results/maintable/real.q.parquet.
Output: results/weak/proxy_vs_truth_tkf.csv, decomp_real_maintable.csv"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys; sys.path.insert(0, _ROOT + "/code/weak")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = _ROOT + "/results/"
A = pd.read_parquet(R + "maintable/calib_s0.q.parquet"); B = pd.read_parquet(R + "weak/calib_bins.q.parquet")
assert (A.series.values == B.series.values).all() and np.allclose(A.demand.values, B.demand.values)
c = B.censored.values == 1; ok = B.rec_ok.values == 1; late = c & ok & (B.so_hour.values >= 12)
d = B.demand.values; s = B.sales.values; r = B.recovered.values; g = B.series.values
def pin(y, q, t): return t * np.maximum(y - q, 0) + (1 - t) * np.maximum(q - y, 0)
rows = []
for tau in [0.5, 0.8, 0.9, 0.95]:
    for m in ["ORA", "TKF", "M4", "M1", "U0", "U2"]:
        q = A[f"{m}_{tau}"].values
        rows.append(dict(tau=tau, method=m, true_cost=pin(d, q, tau).mean(), true_SL=(d <= q).mean(),
                         proxy_unc=pin(s[~c], q[~c], tau).mean(), SL_unc=(s[~c] <= q[~c]).mean(),
                         proxy_late=pin(r[late], q[late], tau).mean(), SL_late=(r[late] <= q[late]).mean()))
    # series-level Wilcoxon U2 vs TKF on each metric
    for met, mask, y in [("true", np.ones(len(d), bool), d), ("unc", ~c, s), ("late", late, r)]:
        sa = pd.Series(np.where(mask, pin(y, A[f"TKF_{tau}"].values, tau), np.nan)).groupby(g).mean()
        sb = pd.Series(np.where(mask, pin(y, A[f"U2_{tau}"].values, tau), np.nan)).groupby(g).mean()
        k = sa.notna() & sb.notna()
        rows.append(dict(tau=tau, method=f"U2 vs TKF [{met}]", rel=sb[k].sum() / sa[k].sum() - 1,
                         share_U2_better=(sb[k] < sa[k]).mean(), p=wilcoxon(sb[k], sa[k]).pvalue))
o = pd.DataFrame(rows); o.to_csv(R + "weak/proxy_vs_truth_tkf.csv", index=False)
pd.set_option("display.width", 250); print(o.round(4).to_string())
# real data: all-days SL estimate for maintable forecasts
import importlib.util
Q = pd.read_parquet(R + "weak/real_bins.q.parquet"); M = pd.read_parquet(R + "maintable/real.q.parquet")
assert (Q.series.values == M.series.values).all()
spec = importlib.util.spec_from_file_location("od", _ROOT + "/code/weak/overforecast_decomp.py")
src = open(_ROOT + "/code/weak/overforecast_decomp.py").read().split("Q = pd.read_parquet")[0]
ns = {}; exec(src, ns)
for m in ["TKF", "KF", "M1", "M4", "U0", "U2"]:
    for t in [0.9]:
        Q[f"q_{m}mt_{t}"] = M[f"{m}_{t}"].values
a, b = ns["analyse"](Q, [f"{m}mt" for m in ["TKF", "KF", "M1", "M4", "U0", "U2"]], [0.9])
a.to_csv(R + "weak/decomp_real_maintable.csv", index=False); print(a.round(3).to_string())
