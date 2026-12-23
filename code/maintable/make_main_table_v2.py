"""v2 (2026-12-11): adds the timing-agnostic baselines ALLREC, ALLIMP, MIG (results/review/agn_<run>) and writes to results/maintable/v2/.
Huber et al. (2019, EJOR) Table 4-style summary for the main-table runs.
Cell = % cost above the best non-oracle method in that column (tau) + achieved service level (share of test days with
demand <= order). Best = lowest pooled mean cost. 'tie' = not significantly different from the best:
two-sided Wilcoxon signed-rank test on per-series mean costs (2,000 series), Holm-adjusted within the column, 5%.
Also key pairwise tests (series-level Wilcoxon + 95% series-bootstrap CI of the pooled relative change).
Usage: python make_main_table.py <run name>... (files results/maintable/<run>.rows.parquet / .csv)"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
R = _ROOT + "/results/maintable/"
RV = _ROOT + "/results/review/"
OUTD = R + "v2/"
ORDER = ["ORA", "M1", "M4", "KF", "TKF", "TKFlog", "MIG", "ALLIMP", "ALLREC", "U0", "U1", "U3", "U2", "U2em"]
PAIRS = [("ALLREC", "U2"), ("ALLIMP", "U2"), ("MIG", "U2"), ("TKF", "U2"), ("TKFlog", "U2"), ("TKF", "TKFlog"), ("U0", "U2"), ("KF", "TKF"), ("M1", "TKF"), ("M1", "U2"), ("M4", "U2"), ("U2", "U2em"), ("TKF", "U0")]
rng = np.random.default_rng(20261211)

def series_means(rows, cols):
    return rows.groupby("series")[cols].mean()

def summarize(run):
    rows = pd.read_parquet(R + run + ".rows.parquet"); summ = pd.read_csv(R + run + ".csv")
    import os
    if os.path.exists(R + "tkflog/" + run + ".rows.parquet"):   # log-TKF (user decision 2026-12-11: in the main table)
        b = pd.read_parquet(R + "tkflog/" + run + ".rows.parquet"); assert (b.series.values == rows.series.values).all()
        for c in b.columns:
            if c.startswith("TKFlog_"): rows[c] = b[c].values
        s2 = pd.read_csv(R + "tkflog/" + run + ".csv"); summ = pd.concat([summ, s2[s2.method == "TKFlog"]])
    if os.path.exists(RV + "agn_" + run + ".rows.parquet"):   # timing-agnostic baselines (v2)
        b = pd.read_parquet(RV + "agn_" + run + ".rows.parquet"); assert (b.series.values == rows.series.values).all()
        for c in b.columns:
            if c.split("_")[0] in ("ALLREC", "ALLIMP", "MIG"): rows[c] = b[c].values
        s3 = pd.read_csv(RV + "agn_" + run + ".csv"); summ = pd.concat([summ, s3[s3.method.isin(["ALLREC", "ALLIMP", "MIG"])][summ.columns.intersection(s3.columns)]])
    taus = sorted(summ.tau.unique()); cells = []; pairs = []
    for tau in taus:
        meths = [m for m in ORDER if f"{m}_{tau}" in rows.columns]
        cols = [f"{m}_{tau}" for m in meths]
        sm = series_means(rows, cols); pooled = rows[cols].mean()
        cand = [m for m in meths if m != "ORA"]
        best = min(cand, key=lambda m: pooled[f"{m}_{tau}"])
        ps = {}
        for m in cand:
            if m == best: continue
            ps[m] = wilcoxon(sm[f"{m}_{tau}"], sm[f"{best}_{tau}"]).pvalue
        adj = dict(zip(ps, multipletests(list(ps.values()), method="holm")[1])) if ps else {}
        for m in meths:
            r = summ[(summ.tau == tau) & (summ.method == m)].iloc[0]
            cells.append(dict(run=run, tau=tau, method=m, cost=pooled[f"{m}_{tau}"],
                              pct_above_best=100 * (pooled[f"{m}_{tau}"] / pooled[f"{best}_{tau}"] - 1),
                              ach_sl=r.csl, best=(m == best), tie_best=(m == best) or (m in adj and adj[m] >= 0.05),
                              p_vs_best_holm=adj.get(m, np.nan)))
        for a, b in PAIRS:
            if f"{a}_{tau}" not in rows.columns or f"{b}_{tau}" not in rows.columns: continue
            ga = rows.groupby("series")[f"{a}_{tau}"].agg(["sum", "count"]); gb = rows.groupby("series")[f"{b}_{tau}"].sum()
            sa, sb = ga["sum"].values, gb.reindex(ga.index).values
            idx = rng.integers(0, len(sa), (2000, len(sa))); boot = sb[idx].sum(1) / sa[idx].sum(1) - 1
            d = sm[f"{b}_{tau}"] - sm[f"{a}_{tau}"]
            pairs.append(dict(run=run, tau=tau, A=a, B=b, rel_change=sb.sum() / sa.sum() - 1, ci_lo=np.quantile(boot, .025),
                              ci_hi=np.quantile(boot, .975), share_B_better=(d < 0).mean(),
                              p_series=wilcoxon(sm[f"{b}_{tau}"], sm[f"{a}_{tau}"]).pvalue))
    return pd.DataFrame(cells), pd.DataFrame(pairs)

def fmt(c):
    t = pd.DataFrame(index=[m for m in ORDER if m in c.method.unique()])
    for tau in sorted(c.tau.unique()):
        x = c[c.tau == tau].set_index("method")
        t[f"tau {tau}"] = [("" if m not in x.index else ("**" if x.loc[m, "tie_best"] else "") + ("best" if x.loc[m, "best"] else f"+{x.loc[m,'pct_above_best']:.1f}%")
                           + ("**" if x.loc[m, "tie_best"] else "") + f" ({x.loc[m,'ach_sl']:.2f})") for m in t.index]
    return t

if __name__ == "__main__":
    allc, allp = [], []
    for run in sys.argv[1:]:
        c, p = summarize(run); allc.append(c); allp.append(p)
        print("\n##", run); print(fmt(c).to_markdown())
    import os; os.makedirs(OUTD, exist_ok=True); pd.concat(allc).to_csv(OUTD + "main_table_cells.csv", index=False); pd.concat(allp).to_csv(OUTD + "main_table_pairs.csv", index=False)
    P = pd.concat(allp); P["rel_change"] = (100 * P.rel_change).round(1)
    print(P[["run", "tau", "A", "B", "rel_change", "share_B_better", "p_series"]].to_string(index=False))
