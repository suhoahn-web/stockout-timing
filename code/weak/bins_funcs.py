"""Shared helpers for bins_analysis.py / calib_proxy_bins.py (pin, compare, series_table, bins)."""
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

