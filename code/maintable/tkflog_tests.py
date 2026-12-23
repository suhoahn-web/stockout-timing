"""Appendix: log-transformed TKF (TKFlog) and TKFlogI (opening stockouts imputed, late ones censored) vs TKF, U2, U2em.
Series-level Wilcoxon signed-rank tests (series mean daily cost), Holm over the 7 tau within each (panel, pair).
A: semi-synthetic panels (true cost). B: calib s0 by the series' training-period share of opening-stockout days.
C: real data on the three proxy criteria (unc, late, lb). Output results/maintable/tkflog/tests_*.csv"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
R = _ROOT + "/results/maintable/"; T = R + "tkflog/"
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
def load(f):
    a = pd.read_parquet(R + f + ".rows.parquet")
    for ext in ["", "_I"]:
        p = T + f + ext + ".rows.parquet"
        if os.path.exists(p):
            b = pd.read_parquet(p); assert (b.series.values == a.series.values).all()
            for c in b.columns:
                if c not in a: a[c] = b[c].values
    return a
def compare(rows, A, B, cols, ids=None):
    sm = rows.groupby("series")[[cols[0], cols[1]]].mean()
    if ids is not None: sm = sm.reindex(ids)
    sm = sm.dropna(); ma, mb = sm[cols[0]], sm[cols[1]]; d = mb - ma
    p = wilcoxon(mb, ma).pvalue if (d != 0).sum() > 0 else 1.0
    tot = rows[list(cols)].dropna() if ids is None else rows[rows.series.isin(ids)][list(cols)].dropna()
    return dict(n_series=len(sm), rel_change=100 * (tot[cols[1]].mean() / tot[cols[0]].mean() - 1), share_B_better=(d < 0).mean(), p=p)
PAIRS = [("TKF", "TKFlog"), ("U2", "TKFlog"), ("U2em", "TKFlog"), ("TKFlog", "TKFlogI"), ("U2", "TKFlogI"), ("U2em", "TKFlogI")]
out = []
for f in ["calib_s0", "calib_s1", "nb_s0"]:
    rows = load(f)
    for A, B in PAIRS:
        res = []
        for tau in TAUS:
            a, b = f"{A}_{tau}", f"{B}_{tau}"
            if a in rows and b in rows: res.append(dict(panel=f, A=A, B=B, tau=tau, **compare(rows, A, B, (a, b))))
        if res:
            for r, q in zip(res, multipletests([r["p"] for r in res], method="holm")[1]): r["p_holm"] = q
            out += res
o = pd.DataFrame(out); o.to_csv(T + "tests_semisyn.csv", index=False)
print(o.round(4).to_string(index=False), flush=True)
# B: calib s0 groups by training-period opening-stockout share (as in results/weak, report 5-14)
sys.path.insert(0, _ROOT + "/code/frn"); os.environ["STOCK_MIN"] = "0.5"; os.environ["STOCK_ABS"] = "0.5"
import frn_pilot as fp
from frn_semisyn_nb import build
df = fp.recover(build(pd.read_parquet(_ROOT + "/data/frn_sub.parquet"), 0))
U = (df.censored == 1) & (df.rec_ok == 0); trm = df.dt < fp.SPLIT
ush = U[trm].groupby(df.series[trm]).mean()
grp = pd.cut(ush, [-1e-9, 0.05, 0.15, 0.30, 1.0], labels=["<5%", "5-15%", "15-30%", ">30%"])
rows = load("calib_s0"); outb = []
for tau in [0.5, 0.9, 0.95, 0.99]:
    for A, B in [("U2", "TKFlog"), ("U2", "TKFlogI"), ("TKFlog", "TKFlogI")]:
        res = [dict(panel="calib_s0", A=A, B=B, tau=tau, group=gn, **compare(rows, A, B, (f"{A}_{tau}", f"{B}_{tau}"), grp.index[grp == gn]))
               for gn in grp.cat.categories]
        for r, q in zip(res, multipletests([r["p"] for r in res], method="holm")[1]): r["p_holm"] = q
        outb += res
ob = pd.DataFrame(outb); ob.to_csv(T + "tests_groups_calib_s0.csv", index=False)
print(ob.round(4).to_string(index=False), flush=True)
# C: real data proxies
a = pd.read_parquet(R + "real.rows.parquet"); b = pd.read_parquet(T + "real.rows.parquet")
assert (a.series.values == b.series.values).all()
for c in b.columns:
    if c not in a: a[c] = b[c].values
outc = []
for crit in ["unc", "late", "lb"]:
    for A, B in [("TKF", "TKFlog"), ("U2", "TKFlog"), ("U2", "TKFlogI"), ("TKFlog", "TKFlogI"), ("U2", "TKFlogR")]:
        res = [dict(A=A, B=B, crit=crit, tau=tau, **compare(a, A, B, (f"{A}_{tau}_{crit}", f"{B}_{tau}_{crit}"))) for tau in TAUS]
        for r, q in zip(res, multipletests([r["p"] for r in res], method="holm")[1]): r["p_holm"] = q
        outc += res
oc = pd.DataFrame(outc); oc.to_csv(T + "tests_real.csv", index=False)
print(oc.round(4).to_string(index=False))
