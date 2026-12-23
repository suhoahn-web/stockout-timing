"""Extract the hourly stockout status (hours 6-21, 16 slots) for the 2,000 analysis series from train.parquet,
aligned with frn_sub.parquet (same series id = store_id*100000+product_id). Output <root>/work/frn_sub_stock.parquet."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
sub = pd.read_parquet(_ROOT + "/data/frn_sub.parquet", columns=["series", "dt"])
ids = set(sub.series.unique())
t = pq.read_table(_ROOT + "/data/frn/train.parquet", columns=["store_id", "product_id", "dt", "hours_stock_status"])
ser = pc.add(pc.multiply(t["store_id"], 100000), t["product_id"]).to_numpy()
m = np.isin(ser, list(ids))
t = t.filter(pa_mask := __import__("pyarrow").array(m))
st = np.array(t["hours_stock_status"].to_pylist(), dtype=np.int8)[:, 6:22]
out = pd.DataFrame(st, columns=[f"s{h}" for h in range(16)])
out.insert(0, "dt", pd.to_datetime(t["dt"].to_numpy())); out.insert(0, "series", ser[m])
out = out.sort_values(["series", "dt"]).reset_index(drop=True)
assert len(out) == len(sub) and (out.series.values == sub.series.values).all() and (out.dt.values == sub.dt.values).all()
out.to_parquet(_ROOT + "/work/frn_sub_stock.parquet"); print(out.shape, out[[f"s{h}" for h in range(16)]].values.mean())
