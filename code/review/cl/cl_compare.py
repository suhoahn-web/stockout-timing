"""Closed-loop comparison: existing results/cl_s{0,1}.csv (ORA, M1, U0, U2) + review cl_tkf_s{0,1}.csv (TKF, TKFlog).
Mean daily cost, CSL, fill, stockout, unrec; cost by 28-day period; U2 - X daily cost difference with a moving-block
bootstrap 95% CI (block 7, 5,000 reps; same as code/stats/wilcoxon_tables.py)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))))  # package root
import numpy as np, pandas as pd
R = _ROOT + "/results/"; O = R + "review/"
def mbb(d, B=5000, L=7, seed=0):
    rng = np.random.default_rng(seed); n = len(d); k = int(np.ceil(n / L)); out = np.empty(B)
    for b in range(B):
        st = rng.integers(0, n - L + 1, k); idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:n]; out[b] = d[idx].mean()
    return np.percentile(out, [2.5, 97.5])
summ, per, diffs = [], [], []
for s in [0, 1]:
    a = pd.concat([pd.read_csv(R + f"cl_s{s}.csv"), pd.read_csv(O + f"cl_tkf_s{s}.csv")]); a["period"] = a.day // 28
    g = a.groupby("method")[["cost", "csl", "fill", "stockout", "unrec", "mean_q"]].mean(); g["seed"] = s; summ.append(g.reset_index())
    p = a.groupby(["method", "period"]).cost.mean().unstack(); p["seed"] = s; per.append(p.reset_index())
    w = a.pivot(index="day", columns="method", values="cost")
    for X in ["ORA", "M1", "U0", "TKF", "TKFlog"]:
        d = (w["U2"] - w[X]).values; lo, hi = mbb(d)
        diffs.append(dict(seed=s, comparison=f"U2 - {X}", mean_diff=d.mean(), pct=100 * (w["U2"].mean() / w[X].mean() - 1), ci_lo=lo, ci_hi=hi,
                          last28_pct=100 * (w["U2"].values[-28:].mean() / w[X].values[-28:].mean() - 1)))
    d = (w["TKFlog"] - w["TKF"]).values; lo, hi = mbb(d)
    diffs.append(dict(seed=s, comparison="TKFlog - TKF", mean_diff=d.mean(), pct=100 * (w["TKFlog"].mean() / w["TKF"].mean() - 1), ci_lo=lo, ci_hi=hi,
                      last28_pct=100 * (w["TKFlog"].values[-28:].mean() / w["TKF"].values[-28:].mean() - 1)))
S = pd.concat(summ); P = pd.concat(per); D = pd.DataFrame(diffs)
S.to_csv(O + "cl_all_summary.csv", index=False); P.to_csv(O + "cl_all_periods.csv", index=False); D.to_csv(O + "cl_all_diffs.csv", index=False)
pd.set_option("display.width", 200)
print(S.round(4).to_string(index=False)); print(P.round(4).to_string(index=False)); print(D.round(4).to_string(index=False))
