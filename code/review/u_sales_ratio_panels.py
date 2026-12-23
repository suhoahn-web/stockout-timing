"""Review 1-4 (iii): opening-stockout-day sales relative to the trailing 28-day mean of non-stockout sales, in the same
definition as restock_stats.py (real data), for the semi-synthetic panels calib s0 and NB s0."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import os, sys, subprocess
code = r'''
import os, sys
PAN, _ROOT = sys.argv[1], sys.argv[2]
if PAN == "calib": os.environ["STOCK_MIN"] = "0.5"; os.environ["STOCK_ABS"] = "0.5"
sys.path.insert(0, _ROOT + "/code/frn")
import numpy as np, pandas as pd, frn_pilot as fp
from frn_semisyn_nb import build
df = fp.recover(build(pd.read_parquet(_ROOT + "/data/frn_sub.parquet"), 0)).sort_values(["series", "dt"]).reset_index(drop=True)
cens = df.censored.values == 1; U = cens & (df.rec_ok.values == 0); g = df.series.values
lvl = pd.Series(np.where(cens, np.nan, df.sales.values)).groupby(g).transform(lambda x: x.shift(1).rolling(28, min_periods=5).mean()).values
ratio = df.sales.values / np.where(lvl > 0, lvl, np.nan)
prev = pd.Series(cens).groupby(g).shift(1).fillna(False).values.astype(bool)
print(PAN, dict(U=U.mean().round(4), median_ratio=np.nanmedian(ratio[U]).round(3), mean_ratio_clip10=np.nanmean(np.clip(ratio[U], 0, 10)).round(3),
     zero_sales=(df.sales.values[U] <= 0).mean().round(3), prev_day_stockout=prev[U].mean().round(3), sales_over_demand=(df.sales.values[U].sum() / df.demand.values[U].sum()).round(3)))
'''
for p in ["calib", "nb"]:
    subprocess.run([sys.executable, "-c", code, p, _ROOT], check=True)
