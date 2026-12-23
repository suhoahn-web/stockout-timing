import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
def load(path, cols=None):
    t = pq.read_table(path, columns=cols)
    out = {}
    for c in t.column_names:
        col = t.column(c)
        if str(col.type).startswith('list'):
            flat = pc.list_flatten(col).to_numpy(zero_copy_only=False)
            out[c] = flat.reshape(len(col), -1)
        else:
            out[c] = col.to_numpy()
    return out
