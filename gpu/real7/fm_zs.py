"""Zero-shot rolling 1-day-ahead forecasts with a second foundation model (block C), target only (no covariates).
python fm_zs.py {moirai,timesfm} <panel> <out.parquet> --hist COL [--ctx 256] [--series_n N]
Context = the last ctx calendar days before each test day (gaps forward-filled, leading gaps dropped).
Output columns series, dt, 0.5, 0.7, 0.8, 0.9 (both models predict deciles 0.1..0.9; no 0.95).
"""
import argparse, time, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("panel"); ap.add_argument("out")
ap.add_argument("--hist", default="y_rec"); ap.add_argument("--ctx", type=int, default=256)
ap.add_argument("--series_n", type=int, default=0); ap.add_argument("--bs", type=int, default=1024)
a = ap.parse_args()
if os.path.exists(a.out): print("skip", a.out); raise SystemExit(0)
SPLIT = pd.Timestamp("2025-04-15"); QS = [0.5, 0.7, 0.8, 0.9]
import os as _os
CK = _os.environ.get("TSFM_CKPT", "checkpoints/")  # folder with the local TimesFM-2.5 / Moirai-2 checkpoints

d = pd.read_parquet(a.panel, columns=["series", "dt", a.hist]); d["series"] = d.series.astype(str)
ser = np.sort(d.series.unique())
if a.series_n: ser = np.sort(np.random.default_rng(0).choice(ser, a.series_n, replace=False))
ctxs, keys = [], []
for s, g in d[d.series.isin(ser)].groupby("series", sort=True):
    g = g.set_index("dt")[a.hist].asfreq("D")
    v = g.ffill().values.astype("float32"); dts = g.index.values; ok = ~np.isnan(g.values)
    for i in np.where((dts >= np.datetime64(SPLIT)) & ok)[0]:
        c = v[max(0, i - a.ctx):i]; c = c[~np.isnan(c)]
        if len(c) == 0: continue
        ctxs.append(c); keys.append((s, dts[i]))
print(a.model, a.hist, "windows", len(ctxs), "series", len(ser), flush=True)
t0 = time.time(); Q = np.zeros((len(ctxs), len(QS)), "float32")

if a.model == "timesfm":
    import timesfm, torch
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(CK + "google__timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=a.ctx, max_horizon=128, normalize_inputs=True,
                                     use_continuous_quantile_head=True, per_core_batch_size=a.bs))
    for i in range(0, len(ctxs), a.bs * 8):
        _, qf = m.forecast(horizon=1, inputs=ctxs[i:i + a.bs * 8])
        qf = np.asarray(qf)[:, 0, :]  # [mean, q0.1 .. q0.9]
        Q[i:i + len(qf)] = qf[:, [int(round(q * 10)) for q in QS]]
        print("done", i + len(qf), round(time.time() - t0), "s", flush=True)
else:
    from gluonts.dataset.common import ListDataset
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    mod = Moirai2Module.from_pretrained(CK + "Salesforce__moirai-2.0-R-small")
    pr = Moirai2Forecast(module=mod, prediction_length=1, context_length=a.ctx, target_dim=1, feat_dynamic_real_dim=0,
                         past_feat_dynamic_real_dim=0).create_predictor(batch_size=a.bs, device="cuda")
    step = a.bs * 16
    for i in range(0, len(ctxs), step):
        ds = ListDataset([{"start": pd.Period("2024-01-01", freq="D"), "target": c} for c in ctxs[i:i + step]], freq="D")
        for j, f in enumerate(pr.predict(ds)):
            Q[i + j] = [float(f.quantile(q)[0]) for q in QS]
        print("done", min(i + step, len(ctxs)), round(time.time() - t0), "s", flush=True)

out = pd.DataFrame(keys, columns=["series", "dt"])
for k, q in enumerate(QS): out[str(q)] = Q[:, k]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); out.to_parquet(a.out, index=False)
print(a.model, "pred done", len(out), "rows", round(time.time() - t0), "s", flush=True)
