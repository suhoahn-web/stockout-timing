"""Paired Wilcoxon signed-rank tests for finished experiments (no GPU needed).

Follows Huber et al. (EJOR 2019): Wilcoxon signed-rank test at the 5% level; in the summary tables a method is
marked when its cost does not differ significantly from the best method of that column.

Unit of pairing (main test): the time series. Each series' mean daily newsvendor (pinball) cost under method A is
paired with the same series' mean cost under method B. Daily costs within a series are autocorrelated, so treating
~175k days as independent pairs would overstate significance; series-level pairing is the conservative choice
(cf. Demsar, JMLR 2006: Wilcoxon signed-rank over independent units for comparing two methods).
Sensitivity (decision level, like Huber's per-order-quantity evaluation): the same test over all individual days,
only where day-level rows exist (LightGBM experiments).

Also reported: pooled relative cost change with a 95% series-bootstrap CI (resampling whole series),
share of series where B is cheaper, Holm-adjusted p-values within each family of comparisons.

Inputs:  <root>/results/*.rows.parquet (LightGBM, day level)
         <root>/results/chronos_per_series/*.csv (Chronos-2 etc., series level, copied from the PC)
Outputs: <root>/results/stats/pairwise_tests.csv, huber_tables.csv
"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

R = _ROOT + "/results/"; C = R + "chronos_per_series/"; OUT = R + "stats/"
os.makedirs(OUT, exist_ok=True)
B = 2000; ALPHA = 0.05


def rows(f):
    return pd.read_parquet(R + f + ".rows.parquet")


class Panel:
    """per-series sums and counts for each method (LightGBM) or per-series means (Chronos)."""

    def __init__(self, sums, counts, day=None, series=None):
        self.sums, self.counts, self.day, self.series = sums, counts, day, series  # day: dict meth -> day array


def lgbm_panel(spec, subset=None):
    """spec: dict label -> (file, column). All files must be row-aligned (checked)."""
    ref = None; sums = {}; day = {}
    for lab, (f, col) in spec.items():
        d = rows(f)
        if ref is None:
            ref = d
        else:
            assert (d.series.values == ref.series.values).all(), f
        v = d[col].values
        if subset is not None:
            v = np.where(ref[subset].values, v, np.nan)
        day[lab] = v
    g = ref.series.values
    cnt = None
    for lab, v in day.items():
        s = pd.Series(v).groupby(g).agg(["sum", "count"])
        sums[lab] = s["sum"]
        if cnt is None:
            cnt = s["count"]
    return Panel(pd.DataFrame(sums), cnt, day, g)


def chronos_panel(fname, cols, rename=None):
    d = pd.read_csv(C + fname + ".csv").set_index("series")
    missing = [c for c in cols if c not in d.columns]
    if missing:
        print("note:", fname, "has no", missing)
    m = d[[c for c in cols if c in d.columns]].copy()
    if rename:
        m.columns = [rename.get(c, c) for c in m.columns]
    return Panel(m, pd.Series(1.0, index=m.index))  # sums = series means, counts = 1 -> series-average


rng = np.random.default_rng(20261211)


def compare(P, a, b):
    """B vs A. negative rel = B cheaper."""
    S = P.sums[[a, b]].copy(); n = P.counts.reindex(S.index)
    ok = S.notna().all(axis=1) & (n > 0)
    S, n = S[ok], n[ok]
    ma, mb = S[a] / n, S[b] / n  # per-series mean cost
    pooled_a, pooled_b = S[a].sum() / n.sum(), S[b].sum() / n.sum()
    rel = pooled_b / pooled_a - 1
    idx = rng.integers(0, len(S), size=(B, len(S)))
    sa, sb = S[a].values, S[b].values
    boot = sb[idx].sum(1) / sa[idx].sum(1) - 1
    diff = (mb - ma).values
    nz = diff[diff != 0]
    p = wilcoxon(mb.values, ma.values, zero_method="wilcox").pvalue if len(nz) > 0 else 1.0
    out = dict(A=a, B=b, n_series=int(ok.sum()), cost_A=pooled_a, cost_B=pooled_b, rel_change=rel,
               ci_lo=np.quantile(boot, 0.025), ci_hi=np.quantile(boot, 0.975),
               share_B_better=(diff < 0).mean(), share_tie=(diff == 0).mean(), median_diff=np.median(diff), p_series=p)
    if P.day is not None:
        da, db = P.day[a], P.day[b]
        k = np.isfinite(da) & np.isfinite(db)
        out["n_days"] = int(k.sum())
        out["p_days"] = wilcoxon(db[k], da[k]).pvalue
    return out


FAMILIES = []  # (family, setting, panel, list of (A,B))


def fam(family, setting, P, pairs, methods=None):
    FAMILIES.append((family, setting, P, pairs, methods or list(P.sums.columns)))


# ---------------------------------------------------------------- T1: intraday recovery (LightGBM, unbiased semi-synthetic)
M1PAIRS = [("M1", "M3a"), ("M4", "M3a"), ("M1", "M4"), ("M3a", "M5")]
for dist, seeds in [("nb", [0, 1, 2]), ("pln", [0, 1])]:
    for s in seeds:
        f = f"frn_{dist}_s{s}.csv"
        cols = {"ORA": "ORA_oracle_0.9", "M1": "M1_naive_0.9", "M4": "M4_censored_0.9", "M3a": "M3a_recover_0.9", "M5": "M5_0.9"}
        have = rows(f).columns
        spec = {k: (f, v) for k, v in cols.items() if v in have}
        pairs = [p for p in M1PAIRS if p[0] in spec and p[1] in spec]
        fam("T1 intraday recovery (LightGBM)", f"{dist.upper()} s{s} tau0.9", lgbm_panel(spec), pairs)

# ---------------------------------------------------------------- T2: unrecoverable (opening) stockouts (LightGBM)
U_PAIRS = [("U0", "U1"), ("U0", "U2_28"), ("U0", "U3"), ("U0", "U2_exp"), ("U2_28", "U2_exp"), ("M1", "U0")]
T2 = [("NB s0 tau0.9", "unrec_s0.csv", "0.9", "unrec_winexp.csv"),
      ("NB s1 tau0.9", "unrec_s1.csv", "0.9", "unrec_exp_s1.csv"),
      ("NB s2 tau0.9", "unrec_s2.csv", "0.9", "unrec_exp_s2.csv"),
      ("PLN s0 tau0.9", "unrec_pln_s0.csv", "0.9", "unrec_exp_pln.csv"),
      ("NB s0 tau0.8", "unrec_s0b.csv", "0.8", "unrec_exp_s0b.csv"),
      ("NB s0 tau0.95", "unrec_s0b.csv", "0.95", "unrec_exp_s0b.csv")]
for setting, f, t, fexp in T2:
    spec = {"ORA": (f, f"ORA_{t}"), "M1": (f, f"M1_{t}"), "U0": (f, f"U0_M3a_{t}"), "U1": (f, f"U1_nanhist_{t}"),
            "U2_28": (f, f"U2_condimp_{t}"), "U3": (f, f"U3_hybrid_{t}"), "U2_exp": (fexp, f"U2_condimp_{t}")}
    fam("T2 unrecoverable stockouts (LightGBM)", setting, lgbm_panel(spec), U_PAIRS)
# window / variant sensitivity, NB s0 tau0.9
spec = {"U2_28": ("unrec_s0.csv", "U2_condimp_0.9"), "U2_56": ("unrec_win56.csv", "U2_condimp_0.9"),
        "U2_exp": ("unrec_winexp.csv", "U2_condimp_0.9"), "U2_uncond": ("unrec_unc_s0.csv", "U2_condimp_0.9")}
fam("T2b imputation-anchor sensitivity (LightGBM)", "NB s0 tau0.9", lgbm_panel(spec),
    [("U2_28", "U2_56"), ("U2_28", "U2_exp"), ("U2_28", "U2_uncond")])
# where do the gains come from: unrecoverable days only / censored days only
for sub in ["U_day", "cens_day"]:
    spec = {"U0": ("unrec_s0.csv", "U0_M3a_0.9"), "U2_28": ("unrec_s0.csv", "U2_condimp_0.9"), "U2_exp": ("unrec_winexp.csv", "U2_condimp_0.9")}
    fam("T2c by day type (LightGBM)", f"NB s0 tau0.9, {sub} only", lgbm_panel(spec, subset=sub), [("U0", "U2_28"), ("U0", "U2_exp")])

# ---------------------------------------------------------------- T3: Chronos-2, unbiased semi-synthetic NB s0, 2,000 series
fam("T3 Chronos-2 zero-shot inputs", "NB s0 tau0.9", chronos_panel("out_zs", ["CZ_oracle", "CZ_naive", "CZ_cov", "CZ_rec"]),
    [("CZ_naive", "CZ_cov"), ("CZ_naive", "CZ_rec")])
fam("T4 Chronos-2 fine-tuning", "NB s0 tau0.9",
    chronos_panel("out_ft2_lab06__out_ft2", ["ZS_oracle", "ZS_naive", "FT_naive", "FT_mask", "ZS_rec", "FT_rec", "FT_mi", "FT_M5"]),
    [("ZS_naive", "FT_naive"), ("ZS_naive", "FT_mask"), ("ZS_naive", "ZS_rec"), ("ZS_rec", "FT_rec"), ("FT_rec", "FT_mi"), ("FT_rec", "FT_M5")])
fam("T5 Chronos-2 unrecoverable stockouts", "NB s0 tau0.9",
    chronos_panel("out_unrec3_lab06__out_unrec3", ["ZS_oracle", "ZS_rec", "FT_rec", "ZS_nan", "ZS_imp", "FT_imp", "ZS_impexp", "FT_impexp", "ZS_impem", "FT_impem"]),
    [("ZS_rec", "ZS_nan"), ("ZS_rec", "ZS_imp"), ("ZS_imp", "ZS_impexp"), ("ZS_impexp", "ZS_impem"),
     ("ZS_imp", "FT_imp"), ("ZS_impexp", "FT_impexp"), ("ZS_impem", "FT_impem"), ("FT_rec", "FT_impem")])

# ---------------------------------------------------------------- T6: calibrated semi-synthetic (real stockout statistics), Chronos-2
for s in [0, 1]:
    cols = ["ZS_oracle", "ZS_rec", "ZS_imp28", "FT_rec", "FT_imp28"] + (["ZS_impem"] if s == 0 else [])
    fam("T6 Chronos-2 calibrated semi-synthetic", f"calib s{s} tau0.9",
        chronos_panel(f"out_followup_lab06__out_A_s{s}", ["all_" + c for c in cols], {"all_" + c: c for c in cols}),
        [("ZS_rec", "ZS_imp28"), ("ZS_rec", "FT_rec"), ("ZS_imp28", "FT_imp28"), ("FT_rec", "FT_imp28"), ("ZS_rec", "FT_imp28")])
# other TSFMs on calib s0
cols = [f"{m}_y_{v}" for m in ["chronos", "moirai", "timesfm"] for v in ["rec", "imp28"]]
fam("T7 other foundation models (zero-shot)", "calib s0 tau0.9",
    chronos_panel("out_followup_lab06__out_C_s0", ["all_" + c for c in cols], {"all_" + c: c for c in cols}),
    [(f"{m}_y_rec", f"{m}_y_imp28") for m in ["chronos", "moirai", "timesfm"]])

# ---------------------------------------------------------------- T8: reconstruction uncertainty (multiple histories), 500 series
cols = ["ZS_oracle_sub", "ZS_imp28_sub", "ens_orig", "ens_mean", "ens_reconly"]
fam("T8 multiple-history ensembles (ZS)", "calib s0 tau0.9, 500 series",
    chronos_panel("out_followup_lab06__out_B2_s0", ["all_" + c for c in cols], {"all_" + c: c for c in cols}),
    [("ZS_imp28_sub", "ens_orig"), ("ZS_imp28_sub", "ens_mean"), ("ZS_imp28_sub", "ens_reconly"), ("ens_reconly", "ens_mean")])
cols = ["ZS_oracle_sub", "ZS_imp28_sub", "FTi_imp28_sub", "FTmi_imp28_sub", "ZS_ens10", "FTi_ens10", "FTmi_ens10"]
fam("T9 uncertainty in fine-tuning and inference", "calib s0 tau0.9, 500 series",
    chronos_panel("out_uncert_lab06__out_U1_s0", ["all_" + c for c in cols], {"all_" + c: c for c in cols}),
    [("ZS_imp28_sub", "ZS_ens10"), ("ZS_imp28_sub", "FTi_imp28_sub"), ("FTi_imp28_sub", "FTi_ens10"),
     ("FTi_imp28_sub", "FTmi_imp28_sub"), ("FTmi_imp28_sub", "FTmi_ens10"), ("ZS_ens10", "FTi_ens10")])

# ---------------------------------------------------------------- T10: real FreshRetailNet data (truth only partly observed)
for metric, lab in [("unc", "uncensored days (observed sales)"), ("late", "late-stockout days (recovered demand)")]:
    cols = ["ZS_naive", "ZS_rec", "ZS_imp28", "ZS_impem", "FT_rec", "FT_imp28", "FT_impem"]
    fam("T10 real data, Chronos-2", lab,
        chronos_panel("out_real7_lab06__out_real7", [f"{metric}_{c}" for c in cols], {f"{metric}_{c}": c for c in cols}),
        [("ZS_naive", "ZS_rec"), ("ZS_rec", "ZS_imp28"), ("ZS_imp28", "ZS_impem"), ("ZS_rec", "FT_rec"), ("ZS_imp28", "FT_imp28"), ("FT_rec", "FT_imp28")])
    cols = [f"{m}_y_{v}" for m in ["chronos", "moirai", "timesfm"] for v in ["rec", "imp28"]]
    fam("T11 real data, other foundation models", lab,
        chronos_panel("out_followup_lab06__out_C_real", [f"{metric}_{c}" for c in cols], {f"{metric}_{c}": c for c in cols}),
        [(f"{m}_y_rec", f"{m}_y_imp28") for m in ["chronos", "moirai", "timesfm"]])
    cols = ["ZS_rec_sub", "ZS_imp28_sub", "FTi_imp28_sub", "ZS_ens10", "FTi_ens10"]
    fam("T12 real data, uncertainty (multiple histories)", lab + ", 537 series",
        chronos_panel("out_uncert_lab06__out_U2_real", [f"{metric}_{c}" for c in cols], {f"{metric}_{c}": c for c in cols}),
        [("ZS_imp28_sub", "ZS_ens10"), ("ZS_imp28_sub", "FTi_imp28_sub"), ("FTi_imp28_sub", "FTi_ens10"), ("ZS_rec_sub", "FTi_ens10")])

# ---------------------------------------------------------------- run
res = []; hub = []
for family, setting, P, pairs, methods in FAMILIES:
    fam_rows = [dict(family=family, setting=setting, **compare(P, a, b)) for a, b in pairs]
    ps = [r["p_series"] for r in fam_rows]
    adj = multipletests(ps, method="holm")[1]
    for r, q in zip(fam_rows, adj):
        r["p_series_holm"] = q
    res += fam_rows
    # Huber-style: cost increase relative to best method of the column; mark if not different from best (5%)
    pooled = {m: P.sums[m].sum() / P.counts.reindex(P.sums.index)[P.sums[m].notna()].sum() for m in methods}
    cand = {m: v for m, v in pooled.items() if not (m.startswith("ORA") or "oracle" in m)}  # oracle = upper bound, excluded from "best"
    best = min(cand, key=cand.get)
    for m in methods:
        r = dict(family=family, setting=setting, method=m, cost=pooled[m], best=best, rel_to_best=pooled[m] / cand[best] - 1)
        if m in cand and m != best:
            c = compare(P, best, m); r["p_vs_best"] = c["p_series"]; r["not_diff_from_best"] = c["p_series"] >= ALPHA
            if "p_days" in c:
                r["p_vs_best_days"] = c["p_days"]
        hub.append(r)

T = pd.DataFrame(res); H = pd.DataFrame(hub)
def verdict(r):  # robust only when test, bootstrap CI and majority of series agree
    if r.p_series_holm >= ALPHA: return "no difference"
    if r.share_B_better > 0.5 and r.ci_hi < 0: return "B clearly better"
    if r.share_B_better < 0.5 and r.ci_lo > 0: return "B clearly worse"
    return "mixed"
T["verdict"] = T.apply(verdict, axis=1)
T.to_csv(OUT + "pairwise_tests.csv", index=False); H.to_csv(OUT + "huber_tables.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(T[["family", "setting", "A", "B", "n_series", "cost_A", "cost_B", "rel_change", "ci_lo", "ci_hi", "share_B_better", "p_series", "p_series_holm"]
        + (["p_days"] if "p_days" in T else [])].round(4).to_string())

# ---------------------------------------------------------------- T13: closed-loop simulation (Trapero et al. IJF 2024 spirit)
# Only day-level aggregates (mean over 500 series per test day) were saved, so the pairing unit is the test day (90 days).
# Days in a closed loop are serially dependent, so the Wilcoxon p-value is complemented by a circular moving-block
# bootstrap CI (Kunsch, Annals of Statistics 1989; block length 7 days).
def block_boot_ratio(a, b, L=7, reps=5000):
    n = len(a); nb = int(np.ceil(n / L)); out = np.empty(reps)
    for r in range(reps):
        st = rng.integers(0, n, nb); idx = ((st[:, None] + np.arange(L)[None, :]) % n).ravel()[:n]
        out[r] = b[idx].mean() / a[idx].mean() - 1
    return np.quantile(out, [0.025, 0.975])

cl_rows = []
for s in [0, 1]:
    d = pd.read_csv(R + f"cl_s{s}.csv").pivot(index="day", columns="method", values="cost")
    fam_rows = []
    for a, b in [("U0", "U2"), ("M1", "U0"), ("M1", "U2")]:
        lo, hi = block_boot_ratio(d[a].values, d[b].values)
        fam_rows.append(dict(family="T13 closed loop (LightGBM)", setting=f"calib s{s} tau0.9, 500 series, 90 days", A=a, B=b,
                             n_days=len(d), cost_A=d[a].mean(), cost_B=d[b].mean(), rel_change=d[b].mean() / d[a].mean() - 1,
                             ci_lo=lo, ci_hi=hi, share_B_better=(d[b] < d[a]).mean(), p_days=wilcoxon(d[b], d[a]).pvalue))
    adj = multipletests([r["p_days"] for r in fam_rows], method="holm")[1]
    for r, q in zip(fam_rows, adj):
        r["p_days_holm"] = q
    cl_rows += fam_rows
CL = pd.DataFrame(cl_rows); CL.to_csv(OUT + "closed_loop_tests.csv", index=False)
print(CL.round(4).to_string())
