"""Do the real-data proxy metrics (uncensored days vs sales; late stockouts vs recovered value) detect the gain that the
TRUE cost shows on the calibrated semi-synthetic panel?  Same bins/tests as bins_analysis.py.
Output: results/weak/bins_calib_proxy.csv"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys; sys.path.insert(0, _ROOT + "/code/weak")
import numpy as np, pandas as pd
import importlib.util
spec = importlib.util.spec_from_file_location("ba_funcs", _ROOT + "/code/weak/bins_funcs.py"); ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
Q = pd.read_parquet(_ROOT + "/work/calib_bins.q.parquet"); st = pd.read_parquet(_ROOT + "/work/calib_bins.train_stats.parquet")
c = Q.censored.values == 1; ok = Q.rec_ok.values == 1; late = c & ok & (Q.so_hour.values >= 12); allm = np.ones(len(Q), bool)
early = c & ok & (Q.so_hour.values < 12); U = c & ~ok
metrics = {"true": (allm, "demand", "pin"), "unc": (~c, "sales", "pin"), "late": (late, "recovered", "pin"),
           "true_unc": (~c, "demand", "pin"), "true_late": (late, "demand", "pin"), "true_early": (early, "demand", "pin"),
           "true_U": (U, "demand", "pin")}
S = ba.series_table(Q, st, metrics, ["ORA", "M1", "U0", "U2"], [0.8, 0.9, 0.95])
res = []
for tau in [0.8, 0.9, 0.95]:
    for met in metrics:
        for a, b in [("U0", "U2"), ("M1", "U0")]:
            res.append(ba.compare(S[f"{met}|{a}|{tau}"].values, S[f"{met}|{b}|{tau}"].values, S.bin.values,
                                  dict(data="calib_semisyn", model="LightGBM", tau=tau, metric=met, A=a, B=b)))
o = pd.concat(res); o.to_csv(_ROOT + "/results/weak/bins_calib_proxy.csv", index=False)
print(o[(o.tau == 0.9)][["metric", "A", "B", "bin", "n_series", "rel_change", "share_B_better", "p_holm"]].round(4).to_string())
