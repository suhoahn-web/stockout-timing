"""EXPLORATORY (added after seeing hybrid_rule.py results; NOT pre-registered): gate on series size instead of the
opening-stockout share. Rule: U2 if scale_i >= c else TKFlog, scale_i = mean training-period sales on non-stockout days.
c chosen per tau on the validation window (last 56 training days; scale uses the whole training period, so the
validation choice sees the validation-window sales in the scale: within-training look-ahead only, no test data)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
M = _ROOT + "/results/maintable/"; O = _ROOT + "/results/review/"
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]; CS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, np.inf]
out = []
for p, s in [("calib", 0), ("calib", 1), ("nb", 0)]:
    f = f"{p}_s{s}"
    a = pd.read_parquet(M + f + ".rows.parquet"); b = pd.read_parquet(M + "tkflog/" + f + ".rows.parquet")
    for c in b.columns:
        if c not in a: a[c] = b[c].values
    v = pd.read_parquet(O + f"val_{p}_s{s}.rows.parquet"); sc = pd.read_csv(O + f"gate_{p}_s{s}.csv", index_col=0)["scale"]
    res = []
    for tau in TAUS:
        hy = lambda r, c: np.where(sc.reindex(r.series).values >= c, r[f"U2_{tau}"].values, r[f"TKFlog_{tau}"].values)
        cv = [hy(v, c).mean() for c in CS]; c = CS[int(np.argmin(cv))]
        h = hy(a, c); r = a[["series"]].copy(); r["H"] = h; r["T"] = a[f"TKFlog_{tau}"].values; r["U"] = a[f"U2_{tau}"].values
        sm = r.groupby("series").mean()
        res.append(dict(panel=f, tau=tau, c=c, share_U2=(sc >= c).mean(), cost_H=h.mean(), pct_vs_TKFlog=100 * (h.mean() / r["T"].mean() - 1),
                        pct_vs_U2=100 * (h.mean() / r["U"].mean() - 1), p_T=wilcoxon(sm.H, sm["T"]).pvalue if (sm.H != sm["T"]).any() else 1,
                        p_U=wilcoxon(sm.H, sm["U"]).pvalue if (sm.H != sm["U"]).any() else 1, better_vs_T=(sm.H < sm["T"]).mean(), better_vs_U=(sm.H < sm["U"]).mean()))
    for k in ["p_T", "p_U"]:
        for r_, q in zip(res, multipletests([r_[k] for r_ in res], method="holm")[1]): r_[k + "_holm"] = q
    out += res
o = pd.DataFrame(out); o.to_csv(O + "hybrid_scale_posthoc.csv", index=False); print(o.round(4).to_string(index=False))
