"""Review 1-2: do the real-data proxies (unc, late, lb) rank methods like the true cost? Calibrated semi-synthetic s0/s1.
Same proxies as code/maintable/proxy_check.py, plus TKFlog. Kendall tau-b / Spearman across methods per tau."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os
os.environ["STOCK_MIN"] = "0.5"; os.environ["STOCK_ABS"] = "0.5"
sys.path.insert(0, _ROOT + "/code/frn")
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr
import frn_pilot as fp
from frn_semisyn_nb import build
R = _ROOT + "/results/maintable/"; O = _ROOT + "/results/review/"
allrows = []
for seed in [0, 1]:
    df = fp.recover(build(pd.read_parquet(_ROOT + "/data/frn_sub.parquet"), seed)).sort_values(["series", "dt"]).reset_index(drop=True)
    te = (df.dt >= fp.SPLIT).values; d = df[te].reset_index(drop=True)
    Q = pd.read_parquet(R + f"calib_s{seed}.q.parquet"); QL = pd.read_parquet(R + f"tkflog/calib_s{seed}.q.parquet")
    assert (Q.series.values == d.series.values).all() and np.allclose(Q.demand.values, d.demand.values)
    assert (QL.series.values == d.series.values).all()
    c = d.censored.values == 1; ok = d.rec_ok.values == 1; late = c & ok & (d.so_hour.values >= 12)
    s = d.sales.values; rec = d.recovered.values; D = d.demand.values
    for tau in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
        for m in ["M1", "M4", "KF", "TKF", "U0", "U2", "U2em", "ORA", "TKFlog"]:
            q = (QL if m == "TKFlog" else Q)[f"{m}_{tau}"].values
            pin = lambda y: tau * np.maximum(y - q, 0) + (1 - tau) * np.maximum(q - y, 0)
            allrows.append(dict(seed=seed, tau=tau, method=m, true_all=pin(D).mean(), proxy_unc=pin(s)[~c].mean(),
                                proxy_late=pin(np.nan_to_num(rec))[late].mean(), proxy_lb=(tau * np.maximum(s - q, 0))[c].mean()))
o = pd.DataFrame(allrows); o.to_csv(O + "proxy_values_calib.csv", index=False)
out = []
for (seed, tau), g in o.groupby(["seed", "tau"]):
    for setname, ms in [("A4_8", ["M1", "M4", "KF", "TKF", "U0", "U2", "U2em", "ORA"]), ("A4_7_noORA", ["M1", "M4", "KF", "TKF", "U0", "U2", "U2em"]),
                        ("9_withTKFlog", ["M1", "M4", "KF", "TKF", "U0", "U2", "U2em", "ORA", "TKFlog"]), ("main5_noORA", ["M1", "TKF", "TKFlog", "U0", "U2"])]:
        h = g[g.method.isin(ms)]
        for p in ["proxy_unc", "proxy_late", "proxy_lb"]:
            kt = kendalltau(h.true_all, h[p]).statistic; sp = spearmanr(h.true_all, h[p]).statistic
            # pairwise direction agreement U2 vs TKF / TKFlog
            out.append(dict(seed=seed, tau=tau, set=setname, proxy=p, n=len(h), kendall=kt, spearman=sp))
k = pd.DataFrame(out); k.to_csv(O + "proxy_kendall.csv", index=False)
print(k[k.set == "A4_8"].pivot_table(index=["seed", "proxy"], columns="tau", values="kendall").round(2).to_string())
print(k[k.set == "A4_7_noORA"].pivot_table(index=["seed", "proxy"], columns="tau", values="kendall").round(2).to_string())
print(k[k.set == "9_withTKFlog"].pivot_table(index=["seed", "proxy"], columns="tau", values="kendall").round(2).to_string())
print(k[k.set == "main5_noORA"].pivot_table(index=["seed", "proxy"], columns="tau", values="kendall").round(2).to_string())
# pairwise sign agreement for the key pairs
pr = []
for (seed, tau), g in o.groupby(["seed", "tau"]):
    g = g.set_index("method")
    for A, B in [("U2", "TKF"), ("U2", "TKFlog"), ("U2", "U0"), ("U2", "M1"), ("TKF", "TKFlog")]:
        r = dict(seed=seed, tau=tau, pair=f"{A}-{B}")
        for col in ["true_all", "proxy_unc", "proxy_late", "proxy_lb"]:
            r[col] = 100 * (g.loc[A, col] / g.loc[B, col] - 1)
        pr.append(r)
pr = pd.DataFrame(pr); pr.to_csv(O + "proxy_pair_signs.csv", index=False)
print(pr[pr.seed == 0].round(1).to_string(index=False))
