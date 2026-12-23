"""Per-series analysis by stockout frequency (Huber et al. 2019, Table 6 style: results split by a data condition).
Series are binned by the TRAINING-period share of unrecoverable (opening) stockout days, U_share, which is known before
forecasting.  Bins as in the Chronos real7 files: <5%, 5-15%, 15-30%, >30%.
For each bin, comparison and metric: pooled relative cost change (sum B / sum A - 1) with 95% series-bootstrap CI,
share of series where B is cheaper, Wilcoxon signed-rank on series means (pairs = series), Holm within each
comparison x metric family (4 bins).
Usage: python bins_analysis.py
Inputs : <root>/work/real_bins.q.parquet (+train_stats), <root>/work/calib_bins.q.parquet (+train_stats),
         results/chronos_per_series/out_real7_lab06__out_real7.csv
Outputs: results/weak/bins_real_lgbm.csv, bins_calib_lgbm.csv, bins_real_chronos.csv, series_real_lgbm.csv, series_calib_lgbm.csv"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
W = _ROOT + "/work/"; R = _ROOT + "/results/"; O = R + "weak/"
EDGES = [-1, 0.05, 0.15, 0.30, 1.01]; LABS = ["<5%", "5-15%", "15-30%", ">30%"]
rng = np.random.default_rng(20261211); B = 2000

def pin(y, q, tau): return tau * np.maximum(y - q, 0) + (1 - tau) * np.maximum(q - y, 0)

def compare(A, Bv, bins, fam):
    out = []
    for lab in LABS + ["All"]:
        m = (bins == lab) if lab != "All" else np.ones(len(A), bool)
        a, b = A[m], Bv[m]; ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]; n = len(a)
        rel = b.sum() / a.sum() - 1
        idx = rng.integers(0, n, (B, n)); bs = b[idx].sum(1) / a[idx].sum(1) - 1
        p = wilcoxon(b, a).pvalue if n >= 5 and np.any(a != b) else np.nan
        out.append(dict(**fam, bin=lab, n_series=n, cost_A=a.mean(), cost_B=b.mean(), rel_change=rel,
                        ci_lo=np.quantile(bs, .025), ci_hi=np.quantile(bs, .975), share_B_better=np.mean(b < a), p=p))
    o = pd.DataFrame(out); mb = o.bin != "All"
    o.loc[mb, "p_holm"] = multipletests(o.loc[mb, "p"].fillna(1), method="holm")[1]
    o.loc[~mb, "p_holm"] = o.loc[~mb, "p"]
    return o

def series_table(Q, stats, metrics, methods, taus):
    """per-series mean cost for each metric (day subset, truth column) x method x tau."""
    rows = {}
    for mname, (mask, ycol, kind) in metrics.items():
        for meth in methods:
            for tau in taus:
                q = Q[f"q_{meth}_{tau}"].values; y = Q[ycol].values
                c = pin(y, q, tau) if kind == "pin" else tau * np.maximum(y - q, 0)
                rows[f"{mname}|{meth}|{tau}"] = pd.Series(np.where(mask, c, np.nan)).groupby(Q.series.values).mean()
    S = pd.DataFrame(rows); S = S.join(stats, how="left")
    S["bin"] = pd.cut(S.U_share, EDGES, labels=LABS).astype(str)
    return S

# ---------------- real data (LightGBM)
Q = pd.read_parquet(W + "real_bins.q.parquet"); st = pd.read_parquet(W + "real_bins.train_stats.parquet")
c = Q.censored.values == 1; ok = Q.rec_ok.values == 1; late = c & ok & (Q.so_hour.values >= 12)
metrics = {"unc": (~c, "sales", "pin"), "late": (late, "recovered", "pin"), "lb": (c, "sales", "lb")}
S = series_table(Q, st, metrics, ["M1", "U0", "U2_28"], [0.8, 0.9, 0.95]); S.to_csv(O + "series_real_lgbm.csv")
res = []
for tau in [0.8, 0.9, 0.95]:
    for met in metrics:
        for a, b in [("U0", "U2_28"), ("M1", "U0"), ("M1", "U2_28")]:
            res.append(compare(S[f"{met}|{a}|{tau}"].values, S[f"{met}|{b}|{tau}"].values, S.bin.values,
                               dict(data="real", model="LightGBM", tau=tau, metric=met, A=a, B=b)))
real = pd.concat(res); real.to_csv(O + "bins_real_lgbm.csv", index=False)
print(S.groupby("bin")[["U_share", "cens_rate", "late_share", "mean_sales"]].agg(["count", "mean"]).round(3).to_string())

# ---------------- calibrated semi-synthetic (truth known)
try:
    Qc = pd.read_parquet(W + "calib_bins.q.parquet"); stc = pd.read_parquet(W + "calib_bins.train_stats.parquet")
    taus_c = sorted({float(k.split("_")[-1]) for k in Qc.columns if k.startswith("q_U2_")})
    all_days = np.ones(len(Qc), bool)
    Sc = series_table(Qc, stc, {"true": (all_days, "demand", "pin")}, ["ORA", "M1", "U0", "U2"], taus_c)
    Sc.to_csv(O + "series_calib_lgbm.csv")
    res = []
    for tau in taus_c:
        for a, b in [("U0", "U2"), ("M1", "U0"), ("M1", "U2")]:
            res.append(compare(Sc[f"true|{a}|{tau}"].values, Sc[f"true|{b}|{tau}"].values, Sc.bin.values,
                               dict(data="calib_semisyn", model="LightGBM", tau=tau, metric="true", A=a, B=b)))
    cal = pd.concat(res); cal.to_csv(O + "bins_calib_lgbm.csv", index=False)
    # gap closed toward the oracle, per bin
    gc = []
    for tau in taus_c:
        for lab in LABS + ["All"]:
            m = (Sc.bin == lab) if lab != "All" else np.ones(len(Sc), bool)
            o, u0, u2, m1 = [Sc.loc[m, f"true|{k}|{tau}"].sum() for k in ["ORA", "U0", "U2", "M1"]]
            gc.append(dict(tau=tau, bin=lab, n=int(m.sum()), ORA=o, M1=m1, U0=u0, U2=u2, gap_U0=u0 / o - 1, gap_U2=u2 / o - 1))
    pd.DataFrame(gc).to_csv(O + "bins_calib_gap.csv", index=False)
    print(Sc.groupby("bin")[["U_share", "cens_rate"]].agg(["count", "mean"]).round(3).to_string())
except FileNotFoundError:
    print("calib not available yet")

# ---------------- Chronos-2 real (series-level file from lab06), re-binned on training-period U_share
ch = pd.read_csv(R + "chronos_per_series/out_real7_lab06__out_real7.csv").set_index("series").join(st[["U_share"]], rsuffix="_train")
ch["bin"] = pd.cut(ch.U_share_train, EDGES, labels=LABS).astype(str)
res = []
for met in ["unc", "late"]:
    for a, b in [("ZS_rec", "ZS_imp28"), ("FT_rec", "FT_imp28"), ("ZS_naive", "ZS_rec"), ("ZS_naive", "FT_imp28")]:
        res.append(compare(ch[f"{met}_{a}"].values, ch[f"{met}_{b}"].values, ch.bin.values,
                           dict(data="real", model="Chronos-2", tau=0.9, metric=met, A=a, B=b)))
pd.concat(res).to_csv(O + "bins_real_chronos.csv", index=False)
print("saved")
