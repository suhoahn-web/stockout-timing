"""Descriptive statistics of the real sample and the two main semi-synthetic panels (Table 2 of the paper, and the
panel statistics quoted in Sections 6.1 and 6.4): shares of stockout, late-stockout and opening-stockout days, the
probability that an opening stockout is followed by another one, the length of runs of opening stockouts, sales on
opening-stockout days as a share of demand (panels only), and the test-period share of late stockouts from 18:00.
Usage: python panel_stats.py [seed]      (default seed 0; writes results/review/panel_stats_table2.csv)
Opening stockout = stockout day whose observed share is below 0.15 (rec_ok == 0), as in frn_pilot.recover."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, subprocess

code = r'''
import os, sys, json
PAN, SEED, ROOT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if PAN == "calibrated": os.environ["STOCK_MIN"] = "0.5"; os.environ["STOCK_ABS"] = "0.5"
if PAN == "nb": os.environ["STOCK_MIN"] = "0"; os.environ["STOCK_ABS"] = "0"
sys.path.insert(0, ROOT + "/code/frn")
import numpy as np, pandas as pd, frn_pilot as fp
raw = pd.read_parquet(ROOT + "/data/frn_sub.parquet")
if PAN == "real":
    df = fp.recover(raw)
else:
    from frn_semisyn_nb import build
    df = fp.recover(build(raw, SEED))
df = df.sort_values(["series", "dt"]).reset_index(drop=True)
cens = df.censored.values == 1; U = cens & (df.rec_ok.values == 0); g = df.series.values
prev = pd.Series(U).groupby(g).shift(1)
has_prev = prev.notna().values; prev_U = prev.fillna(False).values.astype(bool)
te = (df.dt >= fp.SPLIT).values
start = U & ~prev_U                                     # first day of a run of opening stockouts within a series
run = pd.Series(np.cumsum(start)[U]).value_counts().values   # run lengths in days
sold = round(float(100 * df.sales.values[U].sum() / df.demand.values[U].sum()), 1) if PAN != "real" else None
late18 = cens & ~U & (df.so_hour.values >= 12)          # hour index 12 = 18:00 (trading window starts at 06:00)
print(json.dumps(dict(panel=PAN, seed=SEED if PAN != "real" else -1, series=int(df.series.nunique()), series_days=int(len(df)),
    stockout_pct=round(100 * cens.mean(), 2), late_pct=round(100 * (cens & ~U).mean(), 2), opening_pct=round(100 * U.mean(), 2),
    p_opening_after_opening=round(float(U[has_prev & prev_U].mean()), 3),
    p_opening_after_other=round(float(U[has_prev & ~prev_U].mean()), 3),
    opening_run_mean_days=round(float(run.mean()), 2), opening_days_in_runs_of_7_or_more_pct=round(float(100 * run[run >= 7].sum() / run.sum()), 1),
    opening_sales_pct_of_demand=sold,
    test_days=int(te.sum()), test_stockout_free=int((~cens)[te].sum()), test_stockout=int(cens[te].sum()),
    test_late_from_18h=int(late18[te].sum()), test_late_from_18h_pct=round(100 * late18[te].mean(), 2))))
'''

if __name__ == "__main__":
    import json, pandas as pd
    seed = sys.argv[1] if len(sys.argv) > 1 else "0"
    rows = []
    for p in ["real", "calibrated", "nb"]:                # one process per panel: the stock rule is read at import time
        r = subprocess.run([sys.executable, "-c", code, p, seed, _ROOT], check=True, capture_output=True, text=True)
        rows.append(json.loads(r.stdout.strip().splitlines()[-1])); print(rows[-1], flush=True)
    out = _ROOT + "/results/review/panel_stats_table2.csv"
    pd.DataFrame(rows).to_csv(out, index=False); print("written", out)
