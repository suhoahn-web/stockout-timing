"""Do the real-data proxy criteria (unc, late, lb) rank methods correctly? Apply them to the calibrated semi-synthetic
panel (seed 0), where the true cost is known, using the same forecasts as the main table (calib_s0.q.parquet)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os
os.environ["STOCK_MIN"] = "0.5"; os.environ["STOCK_ABS"] = "0.5"
sys.path.insert(0, _ROOT + "/code/frn")
import numpy as np, pandas as pd
import frn_pilot as fp
from frn_semisyn_nb import build
R = _ROOT + "/results/maintable/"
df = fp.recover(build(pd.read_parquet(_ROOT + "/data/frn_sub.parquet"), 0)).sort_values(["series", "dt"]).reset_index(drop=True)
te = (df.dt >= fp.SPLIT).values; d = df[te].reset_index(drop=True)
Q = pd.read_parquet(R + "calib_s0.q.parquet")
assert (Q.series.values == d.series.values).all() and np.allclose(Q.demand.values, d.demand.values)
c = d.censored.values == 1; ok = d.rec_ok.values == 1; late = c & ok & (d.so_hour.values >= 12)
s = d.sales.values; rec = d.recovered.values; D = d.demand.values
out = []
for tau in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    for m in ["M1", "M4", "KF", "TKF", "U0", "U2", "U2em", "ORA"]:
        q = Q[f"{m}_{tau}"].values
        pin = lambda y: tau * np.maximum(y - q, 0) + (1 - tau) * np.maximum(q - y, 0)
        out.append(dict(tau=tau, method=m, true_all=pin(D).mean(), proxy_unc=pin(s)[~c].mean(), proxy_late=pin(np.nan_to_num(rec))[late].mean(),
                        proxy_lb=(tau * np.maximum(s - q, 0))[c].mean(), true_late=pin(D)[late].mean(),
                        sl_true=(D <= q).mean(), sl_unc=(s[~c] <= q[~c]).mean(), sl_late=(rec[late] <= q[late]).mean(), sl_late_true=(D[late] <= q[late]).mean()))
o = pd.DataFrame(out); o.to_csv(R + "proxy_check_calib_s0.csv", index=False)
print("late days share", late.mean().round(3), "mean rec/true on late", (rec[late].sum() / D[late].sum()).round(3))
for col in ["true_all", "proxy_unc", "proxy_late", "proxy_lb", "true_late", "sl_true", "sl_unc", "sl_late"]:
    print(col); print(o.pivot(index="method", columns="tau", values=col).round(4).to_string())
