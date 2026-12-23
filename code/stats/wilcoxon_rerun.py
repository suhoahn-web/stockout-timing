"""Wilcoxon tests for experiments whose day-level rows were re-generated on 2026-12-11 (results/rerun/).
Same method as wilcoxon_tables.py (series-level pairing, Holm within family, series bootstrap CI, day-level sensitivity).
Each rerun is first checked against the originally reported summary CSV (results/*.csv): verified column.
Output: results/stats/pairwise_tests_rerun.csv, results/stats/rerun_check.csv"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

R = _ROOT + "/results/"; RR = R + "rerun/"; OUT = R + "stats/"
rng = np.random.default_rng(20261211); B = 2000


def load(path, col):
    d = pd.read_parquet(path + ".rows.parquet")
    return d.series.values, d[col].values


def check(name, orig, rerun_csv=None):
    a = pd.read_csv(R + orig); b = pd.read_csv(RR + (rerun_csv or orig))
    k = [c for c in ["seed", "tau", "method"] if c in a.columns]
    m = a.merge(b, on=k, suffixes=("_orig", "_rerun"))
    costcol = "cost" if "cost" in a.columns else "cost_unc"
    m["absdiff"] = (m[costcol + "_orig"] - m[costcol + "_rerun"]).abs()
    return dict(experiment=name, n_rows_matched=len(m), n_rows_orig=len(a), max_abs_cost_diff=m.absdiff.max())


def compare(g, a, b, labA, labB):
    k = np.isfinite(a) & np.isfinite(b)
    g, a, b = g[k], a[k], b[k]
    S = pd.DataFrame({"a": a, "b": b, "n": 1.0}).groupby(g).sum()
    ma, mb = S.a / S.n, S.b / S.n
    rel = S.b.sum() / S.a.sum() - 1
    idx = rng.integers(0, len(S), size=(B, len(S)))
    boot = S.b.values[idx].sum(1) / S.a.values[idx].sum(1) - 1
    diff = (mb - ma).values
    return dict(A=labA, B=labB, n_series=len(S), cost_A=a.mean(), cost_B=b.mean(), rel_change=rel,
                ci_lo=np.quantile(boot, .025), ci_hi=np.quantile(boot, .975), share_B_better=(diff < 0).mean(),
                share_tie=(diff == 0).mean(), p_series=wilcoxon(mb, ma).pvalue, n_days=int(k.sum()), p_days=wilcoxon(b, a).pvalue)


fams = []
def fam(family, setting, items, pairs):
    """items: label -> (path_without_.rows.parquet, column); all row-aligned (checked)."""
    ref = None; vals = {}
    for lab, (p, c) in items.items():
        if not os.path.exists(p + ".rows.parquet"):
            print("missing", p); return
        g, v = load(p, c)
        if ref is None: ref = g
        assert (g == ref).all(), (p, c)
        vals[lab] = v
    rows = [dict(family=family, setting=setting, **compare(ref, vals[a], vals[b], a, b)) for a, b in pairs]
    adj = multipletests([r["p_series"] for r in rows], method="holm")[1]
    for r, q in zip(rows, adj): r["p_series_holm"] = q
    fams.extend(rows)


# ---- EM level (LightGBM, unbiased semi-synthetic): compare with existing U0 / U2 rows of the same panel
for lab, s, dist, base, fexp in [("NB s0", 0, "nb", "unrec_s0.csv", "unrec_winexp.csv"), ("NB s1", 1, "nb", "unrec_s1.csv", "unrec_exp_s1.csv"),
                                 ("NB s2", 2, "nb", "unrec_s2.csv", "unrec_exp_s2.csv"), ("PLN s0", 0, "pln", "unrec_pln_s0.csv", "unrec_exp_pln.csv")]:
    tag = f"s{s}" if dist == "nb" else "pln"
    items = {"U0": (R + base, "U0_M3a_0.9"), "U2_28": (R + base, "U2_condimp_0.9"), "U2_exp": (R + fexp, "U2_condimp_0.9"),
             "U2_emexp": (RR + f"unrec_emexp_{tag}.csv", "U2_condimp_0.9")}
    pairs = [("U0", "U2_emexp"), ("U2_exp", "U2_emexp")]
    if os.path.exists(RR + f"unrec_em28_{tag}.csv.rows.parquet"):
        items["U2_em28"] = (RR + f"unrec_em28_{tag}.csv", "U2_condimp_0.9"); pairs += [("U2_28", "U2_em28"), ("U2_emexp", "U2_em28")]
    fam("T14 EM-level imputation (LightGBM)", lab + " tau0.9", items, pairs)
for t in ["0.8", "0.95"]:
    fam("T14 EM-level imputation (LightGBM)", f"NB s0 tau{t}",
        {"U0": (R + "unrec_s0b.csv", f"U0_M3a_{t}"), "U2_exp": (R + "unrec_exp_s0b.csv", f"U2_condimp_{t}"),
         "U2_emexp": (RR + "unrec_emexp_tau.csv", f"U2_condimp_{t}")}, [("U0", "U2_emexp"), ("U2_exp", "U2_emexp")])

# ---- calibrated semi-synthetic (real stockout statistics), LightGBM
C = RR + "cal_unrec_s0.csv"
fam("T15 calibrated semi-synthetic (LightGBM)", "calib s0 tau0.9",
    {"M1": (C, "M1_0.9"), "U0": (C, "U0_M3a_0.9"), "U1": (C, "U1_nanhist_0.9"), "U3": (C, "U3_hybrid_0.9"), "U2_28": (C, "U2_condimp_0.9"),
     "U2_exp": (RR + "cal_exp_s0.csv", "U2_condimp_0.9"), "U2_emexp": (RR + "cal_emexp_s0.csv", "U2_condimp_0.9")},
    [("M1", "U0"), ("U0", "U1"), ("U0", "U3"), ("U0", "U2_28"), ("U2_28", "U2_exp"), ("U2_28", "U2_emexp")])
CT = RR + "cal_tau_rest_s0.csv"
for t in ["0.5", "0.7", "0.8", "0.95", "0.99"]:
    fam("T15b calibrated semi-synthetic by tau (LightGBM)", f"calib s0 tau{t}",
        {"M1": (CT, f"M1_{t}"), "U0": (CT, f"U0_M3a_{t}"), "U2_28": (CT, f"U2_condimp_{t}")}, [("M1", "U0"), ("U0", "U2_28")])

# ---- reconstruction uncertainty (LightGBM, calibrated)
for s in [0, 1]:
    P = RR + f"recunc_cal_s{s}.csv"
    items = {"R0_point": (P, "R0_point_0.9"), "R1_MI": (P, "R1_MI_0.9"), "R2_biascorr": (P, "R2_biascorr_0.9"), "R3_thresh30": (P, "R3_thresh30_0.9"),
             "R1c_MI_meanpres": (RR + f"recunc_cal_mp_s{s}.csv", "R1c_MI_meanpres_0.9")}
    fam("T16 reconstruction uncertainty (LightGBM)", f"calib s{s} tau0.9", items,
        [("R0_point", "R1_MI"), ("R0_point", "R1c_MI_meanpres"), ("R0_point", "R2_biascorr"), ("R0_point", "R3_thresh30"), ("R1c_MI_meanpres", "R1_MI")])

# ---- real FreshRetailNet-LT data (LightGBM, real_unrec_fc.py). Only forecasts q were saved: rebuild the truth proxies
# exactly as the script does (sales on uncensored days, intraday-recovered demand on late-stockout days).
if os.path.exists(RR + "real_fc_t09.csv.q.parquet"):
    sys.path.insert(0, _ROOT + "/code/frn")
    import frn_pilot as fp
    df = fp.recover(pd.read_parquet(_ROOT + "/data/frn_sub.parquet")).sort_values(["series", "dt"]).reset_index(drop=True)
    te = (df.dt >= fp.SPLIT).values
    s_te = df.sales.values[te]; rec_te = df.recovered.values[te]
    Q = pd.read_parquet(RR + "real_fc_t09.csv.q.parquet")
    assert (Q.series.values == df.series.values[te]).all()
    tau = 0.9; pin = lambda y, q: tau * np.maximum(y - q, 0) + (1 - tau) * np.maximum(q - y, 0)
    meths = [c[:-4] for c in Q.columns if c.endswith("_0.9")]
    for metric, mask, truth in [("uncensored days (truth = sales)", Q.unc.values, s_te), ("late-stockout days (truth = recovered)", Q.late.values, rec_te)]:
        vals = {m: np.where(mask, pin(truth, Q[f"{m}_0.9"].values), np.nan) for m in meths}
        rows = [dict(family="T17 real data (LightGBM)", setting=metric, **compare(Q.series.values, vals[a], vals[b], a, b))
                for a, b in [("U0", "U2_28"), ("U0", "U2_exp"), ("U0", "U2_em28"), ("U2_28", "U2_em28")] if a in vals and b in vals]
        adj = multipletests([r["p_series"] for r in rows], method="holm")[1]
        for r, q in zip(rows, adj): r["p_series_holm"] = q
        fams.extend(rows)

T = pd.DataFrame(fams)
def verdict(r):
    if r.p_series_holm >= 0.05: return "no difference"
    if r.share_B_better > 0.5 and r.ci_hi < 0: return "B clearly better"
    if r.share_B_better < 0.5 and r.ci_lo > 0: return "B clearly worse"
    return "mixed"
if len(T):
    T["verdict"] = T.apply(verdict, axis=1)
T.to_csv(OUT + "pairwise_tests_rerun.csv", index=False)

checks = []
for name, f in [("EM emexp s0", "unrec_emexp_s0.csv"), ("EM emexp s1", "unrec_emexp_s1.csv"), ("EM emexp s2", "unrec_emexp_s2.csv"),
                ("EM emexp PLN", "unrec_emexp_pln.csv"), ("EM em28 s0", "unrec_em28_s0.csv"), ("EM em28 s1", "unrec_em28_s1.csv"),
                ("EM em28 PLN", "unrec_em28_pln.csv"), ("EM emexp tau", "unrec_emexp_tau.csv"), ("calib all methods", "cal_unrec_s0.csv"),
                ("calib exp", "cal_exp_s0.csv"), ("calib emexp", "cal_emexp_s0.csv"), ("recunc s0", "recunc_cal_s0.csv"), ("recunc s1", "recunc_cal_s1.csv"),
                ("recunc mp s0", "recunc_cal_mp_s0.csv"), ("recunc mp s1", "recunc_cal_mp_s1.csv"), ("real data", "real_fc_t09.csv")]:
    if os.path.exists(RR + f):
        checks.append(check(name, f))
if os.path.exists(RR + "cal_tau_rest_s0.csv"):
    checks.append(check("calib by tau", "cal_tau_all_s0.csv", "cal_tau_rest_s0.csv"))
CK = pd.DataFrame(checks); CK.to_csv(OUT + "rerun_check.csv", index=False)
pd.set_option("display.width", 250)
print(CK.to_string())
if len(T):
    print(T[["family", "setting", "A", "B", "n_series", "cost_A", "cost_B", "rel_change", "ci_lo", "ci_hi", "share_B_better", "p_series_holm", "p_days", "verdict"]].round(4).to_string())
