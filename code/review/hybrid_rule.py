"""Review 2-3 / design A: selection rule 'U2 if the training-period opening-stockout share u_i >= k, else TKFlog'.
Threshold variants (results/review/DESIGN.md): H-fix (k=5%), H-val (k per tau minimising cost on the last 56 training days,
models refitted without those days: results/review/val_*.rows.parquet), H-xs (k chosen on another panel's test period),
PS-val (per-series choice by validation cost), H-oracle (k chosen on the panel's own test period; ceiling only).
Series-level Wilcoxon signed-rank on series-mean daily true cost, Holm over the 7 tau within panel x variant x comparator."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
M = _ROOT + "/results/maintable/"; O = _ROOT + "/results/review/"
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
KS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, np.inf]
PANELS = [("calib", 0), ("calib", 1), ("nb", 0)]

def gate_shares(panel, seed):
    """u_i on the full training period (dt<SPLIT) and on the pre-validation period (dt<SPLIT-56d), computed exactly as the
    methods see it (fp.recover with the corresponding split)."""
    cache = O + f"gate_{panel}_s{seed}.csv"
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0)
    code = f"""
import os, sys
_ROOT = {_ROOT!r}
if '{panel}' == 'calib': os.environ['STOCK_MIN'] = '0.5'; os.environ['STOCK_ABS'] = '0.5'
sys.path.insert(0, _ROOT + '/code/frn')
import numpy as np, pandas as pd, frn_pilot as fp
from frn_semisyn_nb import build
p = build(pd.read_parquet(_ROOT + '/data/frn_sub.parquet'), {seed})
SP = fp.SPLIT; out = {{}}
for nm, sp in (('u_full', SP), ('u_val', SP - pd.Timedelta(days=56))):
    fp.SPLIT = sp; q = p[p.dt < SP].reset_index(drop=True) if nm == 'u_val' else p
    d = fp.recover(q.copy()); U = (d.censored == 1) & (d.rec_ok == 0); m = d.dt < sp
    out[nm] = U[m].groupby(d.series[m]).mean()
fp.SPLIT = SP
m = (p.dt < SP) & (p.censored == 0); out['scale'] = p.sales[m].groupby(p.series[m]).mean()
m2 = p.dt < SP; out['scale_allsales'] = p.sales[m2].groupby(p.series[m2]).mean()
pd.DataFrame(out).to_csv('{cache}')
"""
    import subprocess; subprocess.run([sys.executable, "-c", code], check=True)
    return pd.read_csv(cache, index_col=0)

def load_test(panel, seed):
    f = f"{panel}_s{seed}"
    a = pd.read_parquet(M + f + ".rows.parquet"); b = pd.read_parquet(M + "tkflog/" + f + ".rows.parquet")
    assert (a.series.values == b.series.values).all()
    for c in b.columns:
        if c not in a: a[c] = b[c].values
    return a
def hyb(rows, u, k, tau):
    use = (u.reindex(rows.series).values >= k)
    return np.where(use, rows[f"U2_{tau}"].values, rows[f"TKFlog_{tau}"].values)
def best_k(rows, u, tau):
    c = [hyb(rows, u, k, tau).mean() for k in KS]; return KS[int(np.argmin(c))], c

tests = {}; vals = {}; gates = {}
for p, s in PANELS:
    tests[(p, s)] = load_test(p, s); vals[(p, s)] = pd.read_parquet(O + f"val_{p}_s{s}.rows.parquet"); gates[(p, s)] = gate_shares(p, s)
out = []; kgrid = []
for (p, s), rows in tests.items():
    u = gates[(p, s)].u_full; uv = gates[(p, s)].u_val; vr = vals[(p, s)]
    for tau in TAUS:
        kv, cv = best_k(vr, uv, tau); ko, co = best_k(rows, u, tau)
        for k, c1, c2 in zip(KS, cv, co): kgrid.append(dict(panel=p, seed=s, tau=tau, k=k, val_cost=c1, test_cost=c2))
        # per-series choice on validation cost
        vm = vr.groupby("series")[[f"U2_{tau}", f"TKFlog_{tau}"]].mean(); pick_u2 = (vm[f"U2_{tau}"] < vm[f"TKFlog_{tau}"])
        variants = {"H-fix(k=5%)": (0.05, hyb(rows, u, 0.05, tau)), "H-val": (kv, hyb(rows, u, kv, tau)),
                    "PS-val": (np.nan, np.where(pick_u2.reindex(rows.series).fillna(False).values, rows[f"U2_{tau}"].values, rows[f"TKFlog_{tau}"].values)),
                    "H-oracle(ceiling)": (ko, hyb(rows, u, ko, tau))}
        for (p2, s2) in PANELS:
            if (p2, s2) != (p, s) and (p2, s2) in [("calib", 0), ("calib", 1)] and not (p == "nb" and s2 == 1):
                kx, _ = best_k(tests[(p2, s2)], gates[(p2, s2)].u_full, tau)
                variants[f"H-xs(k from {p2} s{s2})"] = (kx, hyb(rows, u, kx, tau))
        for name, (k, hc) in variants.items():
            r = rows[["series"]].copy(); r["H"] = hc; r["U2"] = rows[f"U2_{tau}"].values; r["TKFlog"] = rows[f"TKFlog_{tau}"].values
            sm = r.groupby("series")[["H", "U2", "TKFlog"]].mean()
            rec = dict(panel=p, seed=s, tau=tau, variant=name, k=k, share_series_U2=np.mean(u.reindex(sm.index).values >= k) if np.isfinite(k) else (0.0 if k == np.inf else np.nan),
                       cost_H=r.H.mean(), cost_U2=r.U2.mean(), cost_TKFlog=r.TKFlog.mean(), cost_best_single=min(r.U2.mean(), r.TKFlog.mean()))
            if name == "PS-val": rec["share_series_U2"] = pick_u2.reindex(sm.index).fillna(False).mean()
            for comp in ["TKFlog", "U2"]:
                d = sm.H - sm[comp]
                rec[f"pct_vs_{comp}"] = 100 * (rec["cost_H"] / rec[f"cost_{comp}"] - 1)
                rec[f"better_share_vs_{comp}"] = (d < 0).mean(); rec[f"worse_share_vs_{comp}"] = (d > 0).mean()
                rec[f"p_vs_{comp}"] = wilcoxon(sm.H, sm[comp]).pvalue if (d != 0).sum() > 0 else 1.0
            out.append(rec)
o = pd.DataFrame(out)
for comp in ["TKFlog", "U2"]:
    o[f"pholm_vs_{comp}"] = np.nan
    for _, idx in o.groupby(["panel", "seed", "variant"]).groups.items():
        o.loc[idx, f"pholm_vs_{comp}"] = multipletests(o.loc[idx, f"p_vs_{comp}"].values, method="holm")[1]
o.to_csv(O + "hybrid_rule.csv", index=False); pd.DataFrame(kgrid).to_csv(O + "hybrid_kgrid.csv", index=False)
pd.set_option("display.width", 250)
for (p, s), g in o.groupby(["panel", "seed"]):
    print(f"== {p} s{s}")
    print(g[["tau", "variant", "k", "share_series_U2", "cost_H", "cost_U2", "cost_TKFlog", "pct_vs_TKFlog", "pholm_vs_TKFlog", "better_share_vs_TKFlog", "pct_vs_U2", "pholm_vs_U2", "better_share_vs_U2"]].round(4).to_string(index=False))
