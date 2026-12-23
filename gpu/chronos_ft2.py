"""Chronos-2 fine-tuning on the FULL semisyn_nb_s0 panel (2,000 series), incl. FT_M5.

Usage: python chronos_ft2.py <panel.parquet> <workdir> --stage {prep,fit,pred} --variants V[,V..]
        [--steps N] [--lr X] [--bs B] [--pred_bs B]
Model path from env CHRONOS_MODEL (default amazon/chronos-2). Training uses dt < 2025-04-15 only.
Test: rolling 1-day-ahead for dt >= 2025-04-15, ctx 256 (windows stacked, id = series|day; with
cross_learning=False this equals the per-day loop of chronos_zeroshot.py). fp32 training (bf16/tf32 off).

Targets (rng = default_rng(7) over all rows, in this order):
  target_mask = sales, NaN on censored days
  target_rec  = recovered (sales if NaN), NaN on censored & not rec_ok days
  target_mi_k = sales + NegBin(4, mean mu) on censored & rec_ok, NaN on censored & not rec_ok, k = 0..4
  mu = clip(nan_to_num(recovered - sales), 0, 1e4)
FT_M5: each time the trainer samples a series, its whole target row is redrawn as
  sales + NegBin(r=4, mean=mu) on censored & rec_ok days (fresh draw), NaN on censored & not rec_ok, sales otherwise,
  via a wrapper around Chronos2Dataset._construct_slice. The loss code is untouched; in expectation over draws
  the gradient on censored days equals that of E[pinball(D - q)] under the recovery distribution (M5).
"""
import argparse, os, time, json
import numpy as np, pandas as pd, torch

SPLIT = pd.Timestamp("2025-04-15")
KNOWN = ["discount", "activity_flag", "holiday_flag", "avg_temperature", "precpt"]
CTX = 256
QL = [0.5, 0.7, 0.8, 0.9, 0.95]
MODEL = os.environ.get("CHRONOS_MODEL", "amazon/chronos-2")
NB_R = 4


def build(panel):
    d = pd.read_parquet(panel)
    rng = np.random.default_rng(7)
    cens = d.censored.values == 1; ok = d.rec_ok.values == 1
    mu = np.clip(np.nan_to_num(d.recovered.values - d.sales.values, nan=0), 0, 1e4)
    d["mu"] = mu
    d["target_mask"] = np.where(cens, np.nan, d.sales.values)
    d["target_rec"] = np.where(cens & ~ok, np.nan, d.recovered.fillna(d.sales))
    for k in range(5):
        extra = rng.negative_binomial(NB_R, NB_R / (NB_R + np.maximum(mu, 1e-6)))
        d[f"target_mi{k}"] = np.where(cens, np.where(ok, d.sales.values + extra, np.nan), d.sales.values)
    print("rows", len(d), "series", d.series.nunique(), "censored share", round(d.censored.mean(), 4),
          "cens&rec_ok", round((cens & ok).mean(), 4), flush=True)
    d["rec_fill"] = d.target_rec.fillna(d.sales)
    d["series"] = d.series.astype(str)
    d = d.sort_values(["series", "dt"]).reset_index(drop=True)
    r = d.groupby("series").dt.agg(["min", "max"])
    grid = pd.concat([pd.DataFrame({"series": s, "dt": pd.date_range(x["min"], x["max"], freq="D")})
                      for s, x in r.iterrows()], ignore_index=True)
    grid["dt"] = grid.dt.astype(d.dt.dtype)
    full = grid.merge(d, on=["series", "dt"], how="left")
    print("gap-filled", len(full), flush=True)
    return d, full


def device():
    if torch.cuda.is_available(): return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available(): return "xpu"
    return "cpu"


def train_df(full, v):
    tr = full[full.dt < SPLIT]
    if v == "FT_mi":
        parts = []
        for k in range(5):
            x = tr[["series", "dt"] + KNOWN].copy()
            x["target"] = tr[f"target_mi{k}"].values
            x["series"] = x.series + f"_mi{k}"
            parts.append(x)
        x = pd.concat(parts, ignore_index=True)
    else:
        col = {"FT_naive": "sales", "FT_mask": "target_mask", "FT_rec": "target_rec", "FT_M5": "target_rec"}[v]
        x = tr[["series", "dt"] + KNOWN].copy(); x["target"] = tr[col].values
    return x.sort_values(["series", "dt"]).reset_index(drop=True), tr


class M5Resampler:
    """Wraps Chronos2Dataset._construct_slice: before each TRAIN slice, the sampled series' target row
    is replaced by a fresh stochastic imputation. Keyed by id() of the prepared context tensor."""

    def __init__(self, inputs, tr):
        self.info = {}
        g = {s: x for s, x in tr.groupby("series", sort=True)}
        for s, inp in zip(sorted(g), inputs):
            x = g[s]
            assert inp["context"].shape[-1] == len(x), (s, inp["context"].shape, len(x))
            sales = x.sales.values.astype("float64")
            cens = (x.censored.values == 1)  # NaN (grid gap) -> False
            ok = (x.rec_ok.values == 1)
            self.info[id(inp["context"])] = (sales, x.mu.values.astype("float64"), cens & ok, cens & ~ok)
        self.rng = np.random.default_rng(123)
        self.n_draws = 0; self.n_miss = 0

    def draw(self, key):
        sales, mu, co, cn = self.info[key]
        t = sales.copy()  # NaN where the grid has no observation
        if co.any():
            m = np.maximum(mu[co], 1e-6)
            t[co] = sales[co] + self.rng.negative_binomial(NB_R, NB_R / (NB_R + m))
        t[cn] = np.nan
        return torch.tensor(t, dtype=torch.float32)

    def install(self):
        from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
        orig = Chronos2Dataset._construct_slice
        rs = self

        def wrapped(ds, input_idx):
            if ds.mode != DatasetMode.TRAIN:
                return orig(ds, input_idx)
            prepared = ds.inputs[input_idx]
            key = id(prepared["context"])
            if key not in rs.info:
                rs.n_miss += 1
                return orig(ds, input_idx)
            ctx = prepared["context"].clone()
            ctx[0] = rs.draw(key)
            tmp = dict(prepared); tmp["context"] = ctx
            ds.inputs[input_idx] = tmp
            try:
                return orig(ds, input_idx)
            finally:
                ds.inputs[input_idx] = prepared
                rs.n_draws += 1

        Chronos2Dataset._construct_slice = wrapped


def do_fit(a, full, v):
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_data_frame
    out = os.path.join(a.work, "ckpt", v)
    if os.path.exists(os.path.join(out, "finetuned-ckpt")):
        print("skip fit", v, flush=True); return
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=device())
    x, tr = train_df(full, v)
    print(v, "train rows", len(x), "series", x.series.nunique(), "target non-NaN", int(x.target.notna().sum()), flush=True)
    inp = from_data_frame(x, target_columns=["target"], prediction_length=1, known_covariates_names=KNOWN,
                          id_column="series", timestamp_column="dt")
    rs = None
    if v == "FT_M5":
        rs = M5Resampler(inp, tr); rs.install()
        # self-test: a draw keeps uncensored days = sales and unrecoverable censored days NaN
        k = next(iter(rs.info)); s, mu, co, cn = rs.info[k]; t = rs.draw(k).numpy()
        unc = ~co & ~cn & ~np.isnan(s)
        chk = (np.allclose(t[unc], s[unc]), bool(np.isnan(t[cn]).all()), bool((t[co] >= s[co] - 1e-3).all()))
        print("M5 self-test (uncensored=sales, unrecoverable=NaN, draw>=sales):", chk, flush=True)
        assert all(chk)
        print("M5 hook installed for", len(rs.info), "series; mean extra on cens&ok",
              float(np.mean(t[co] - s[co])) if co.any() else None, "vs mean mu", float(mu[co].mean()) if co.any() else None, flush=True)
    t0 = time.time()
    pipe.fit(inp, prediction_length=1, finetune_mode="lora", context_length=CTX, learning_rate=a.lr,
             num_steps=a.steps, batch_size=a.bs, output_dir=out, logging_steps=100, disable_tqdm=True, seed=0,
             bf16=False, tf32=False)
    sec = time.time() - t0
    info = dict(variant=v, mode="lora", steps=a.steps, lr=a.lr, batch_size=a.bs, ctx=CTX, sec=round(sec, 1))
    if rs:
        info.update(m5_draws=rs.n_draws, m5_misses=rs.n_miss)
        print("M5 draws", rs.n_draws, "misses", rs.n_miss, flush=True)
        assert rs.n_draws > 0 and rs.n_miss == 0
    json.dump(info, open(os.path.join(out, "fit_info.json"), "w"))
    print(v, "fit done", round(sec), "s", flush=True)


def windows(test, full, col, series):
    fg = {s: g for s, g in full[full.series.isin(series)].groupby("series")}
    ctxs, futs = [], []
    for s, g in test[test.series.isin(series)].groupby("series"):
        h = fg[s]; hd = h.dt.values; hv = h[col].values.astype("float32"); hk = h[KNOWN].values.astype("float64")
        for i, day in enumerate(g.dt.values):
            m = (hd < day) & (hd >= day - np.timedelta64(CTX, "D"))
            if not m.any(): continue
            wid = f"{s}|{str(day)[:10]}"
            c = pd.DataFrame(hk[m], columns=KNOWN); c["target"] = hv[m]; c["dt"] = hd[m]; c["series"] = wid
            ctxs.append(c)
            f = g.iloc[[i]].copy(); f["series"] = wid; futs.append(f)
    c = pd.concat(ctxs, ignore_index=True); f = pd.concat(futs, ignore_index=True)
    return c[["series", "dt", "target"] + KNOWN], f[["series", "dt"] + KNOWN]


def do_pred(a, d, full, v):
    from chronos import Chronos2Pipeline
    path = os.path.join(a.work, "pred", f"{v}.parquet")
    if os.path.exists(path):
        print("skip pred", v, flush=True); return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    col = {"FT_naive": "sales", "FT_mask": "target_mask", "FT_rec": "rec_fill", "FT_mi": "rec_fill",
           "FT_M5": "rec_fill", "ZS_naive": "sales", "ZS_rec": "rec_fill", "ZS_oracle": "demand"}[v]
    src = MODEL if v.startswith("ZS") else os.path.join(a.work, "ckpt", v, "finetuned-ckpt")
    pipe = Chronos2Pipeline.from_pretrained(src, device_map=device())
    t0 = time.time()
    test = d[d.dt >= SPLIT][["series", "dt"] + KNOWN]
    ser = np.sort(test.series.unique()); res = []
    for i in range(0, len(ser), 250):
        c, f = windows(test, full, col, ser[i:i + 250])
        p = pipe.predict_df(c, future_df=f, id_column="series", timestamp_column="dt", target="target",
                            prediction_length=1, quantile_levels=QL, batch_size=a.pred_bs)
        p = p.rename(columns={"timestamp": "dt"}) if "timestamp" in p.columns else p
        p["series"] = p.series.str.split("|").str[0]
        res.append(p)
        print(v, "chunk", i // 250 + 1, "of", -(-len(ser) // 250), round(time.time() - t0), "s", flush=True)
    out = pd.concat(res, ignore_index=True)
    out.to_parquet(path, index=False)
    print(v, "pred done", len(out), "rows", round(time.time() - t0), "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel"); ap.add_argument("work")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--variants", default="")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--pred_bs", type=int, default=1024)
    a = ap.parse_args()
    d, full = build(a.panel)
    if a.stage == "prep":
        return
    for v in a.variants.split(","):
        np.random.seed(0); torch.manual_seed(0)
        if a.stage == "fit":
            do_fit(a, full, v)
        else:
            do_pred(a, d, full, v)


if __name__ == "__main__":
    main()
