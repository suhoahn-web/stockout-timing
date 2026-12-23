"""Chronos-2 on the REAL FreshRetailNet 2,000-series panel (real_panel.parquet from build_real_panel.py).

Usage: python chronos_real.py <real_panel.parquet> <workdir> --stage {fit,pred} --variants V[,V..] [--steps N]
Same settings as run5 (ctx 256, rolling 1-day-ahead over dt >= 2025-04-15, LoRA r=8, lr 1e-4, bs 256, fp32).
History input at inference:
  ZS_naive y_naive | ZS_rec y_rec | ZS_imp28 y_imp28 | ZS_impem y_impem
  FT_rec y_rec | FT_imp28 y_imp28 | FT_impem y_impem
Training targets (dt < split):
  FT_rec   : y_rec, NaN on U days (excluded from the loss)
  FT_imp28 : y_rec, and on U days a FRESH draw per sampled window from Gamma(shape 3, scale lvl28/3) truncated to > sales
  FT_impem : same with lvlem
Reuses windows()/device() from chronos_ft2.py and the _construct_slice hook pattern from chronos_unrec.py.
"""
import argparse, os, time, json
import numpy as np, pandas as pd, torch
from scipy.stats import gamma
import chronos_ft2 as F

K = 3.0
HIST = {"ZS_naive": "y_naive", "ZS_rec": "y_rec", "ZS_imp28": "y_imp28", "ZS_impem": "y_impem",
        "FT_rec": "y_rec", "FT_imp28": "y_imp28", "FT_impem": "y_impem"}


def build(panel):
    d = pd.read_parquet(panel)
    d["series"] = d.series.astype(str)
    d = d.sort_values(["series", "dt"]).reset_index(drop=True)
    r = d.groupby("series").dt.agg(["min", "max"])
    grid = pd.concat([pd.DataFrame({"series": s, "dt": pd.date_range(x["min"], x["max"], freq="D")})
                      for s, x in r.iterrows()], ignore_index=True)
    grid["dt"] = grid.dt.astype(d.dt.dtype)
    full = grid.merge(d, on=["series", "dt"], how="left")
    full["U"] = full.U.fillna(0).astype(bool)
    print("rows", len(d), "series", d.series.nunique(), "gap-filled", len(full), "censored", round(d.censored.mean(), 4),
          "U", round(d.U.mean(), 4), flush=True)
    return d, full


def trunc_gamma(rng, s, lvl):
    sc = np.maximum(lvl, 1e-6) / K
    Fs = gamma.cdf(s, K, scale=sc)
    u = Fs + rng.random(len(s)) * (1 - Fs)
    x = gamma.ppf(np.minimum(u, 1 - 1e-12), K, scale=sc)
    return np.maximum(np.where(np.isfinite(x), x, s), s)


class GammaResampler:
    def __init__(self, inputs, tr, lvl_col):
        self.info = {}
        g = {s: x for s, x in tr.groupby("series", sort=True)}
        for s, inp in zip(sorted(g), inputs):
            x = g[s]
            assert inp["context"].shape[-1] == len(x), (s, inp["context"].shape, len(x))
            Um = x.U.values.astype(bool)
            self.info[id(inp["context"])] = (x.y_rec.values.astype("float64"), Um, x.sales.values[Um].astype("float64"),
                                             x[lvl_col].values[Um].astype("float64"))
        self.rng = np.random.default_rng(321); self.n_draws = 0; self.n_miss = 0

    def draw(self, key):
        base, Um, s, lvl = self.info[key]
        t = base.copy()
        if Um.any():
            t[Um] = trunc_gamma(self.rng, s, lvl)
        return torch.tensor(t, dtype=torch.float32)

    def install(self):
        from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
        orig = Chronos2Dataset._construct_slice; rs = self

        def wrapped(ds, input_idx):
            if ds.mode != DatasetMode.TRAIN:
                return orig(ds, input_idx)
            prepared = ds.inputs[input_idx]; key = id(prepared["context"])
            if key not in rs.info:
                rs.n_miss += 1; return orig(ds, input_idx)
            ctx = prepared["context"].clone(); ctx[0] = rs.draw(key)
            tmp = dict(prepared); tmp["context"] = ctx; ds.inputs[input_idx] = tmp
            try:
                return orig(ds, input_idx)
            finally:
                ds.inputs[input_idx] = prepared; rs.n_draws += 1

        Chronos2Dataset._construct_slice = wrapped


def do_fit(a, full, v):
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_data_frame
    out = os.path.join(a.work, "ckpt", v)
    if os.path.exists(os.path.join(out, "finetuned-ckpt")):
        print("skip fit", v, flush=True); return
    pipe = Chronos2Pipeline.from_pretrained(F.MODEL, device_map=F.device())
    tr = full[full.dt < F.SPLIT].sort_values(["series", "dt"]).reset_index(drop=True)
    x = tr[["series", "dt"] + F.KNOWN].copy()
    x["target"] = np.where(tr.U.values, np.nan, tr.y_rec.values)  # FT_rec; U overwritten per draw for FT_imp*
    print(v, "train rows", len(x), "series", x.series.nunique(), "U rows in train", int(tr.U.sum()),
          "target non-NaN", int(np.isfinite(x.target).sum()), flush=True)
    inp = from_data_frame(x, target_columns=["target"], prediction_length=1, known_covariates_names=F.KNOWN,
                          id_column="series", timestamp_column="dt")
    rs = None
    if v in ("FT_imp28", "FT_impem"):
        rs = GammaResampler(inp, tr, "lvl28" if v == "FT_imp28" else "lvlem"); rs.install()
        k = next(k for k, i in rs.info.items() if i[1].any()); base, Um, s, lvl = rs.info[k]; t = rs.draw(k).numpy()
        chk = (np.allclose(t[~Um], base[~Um], equal_nan=True), bool((t[Um] >= s - 1e-3).all()), bool(np.isfinite(t[Um]).all()))
        print("self-test (non-U = y_rec, U draw >= sales, finite):", chk, "mean draw", round(float(t[Um].mean()), 3),
              "mean lvl", round(float(lvl.mean()), 3), flush=True)
        assert all(chk)
    t0 = time.time()
    pipe.fit(inp, prediction_length=1, finetune_mode="lora", context_length=F.CTX, learning_rate=a.lr,
             num_steps=a.steps, batch_size=a.bs, output_dir=out, logging_steps=100, disable_tqdm=True, seed=0,
             bf16=False, tf32=False)
    sec = time.time() - t0
    info = dict(variant=v, mode="lora", steps=a.steps, lr=a.lr, batch_size=a.bs, ctx=F.CTX, sec=round(sec, 1))
    if rs:
        info.update(draws=rs.n_draws, misses=rs.n_miss); assert rs.n_draws > 0 and rs.n_miss == 0
    json.dump(info, open(os.path.join(out, "fit_info.json"), "w"))
    print(v, "fit done", round(sec), "s", info, flush=True)


def do_pred(a, d, full, v):
    from chronos import Chronos2Pipeline
    path = os.path.join(a.work, "pred", f"{v}.parquet")
    if os.path.exists(path):
        print("skip pred", v, flush=True); return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    src = F.MODEL if v.startswith("ZS") else os.path.join(a.work, "ckpt", v, "finetuned-ckpt")
    pipe = Chronos2Pipeline.from_pretrained(src, device_map=F.device())
    t0 = time.time()
    test = d[d.dt >= F.SPLIT][["series", "dt"] + F.KNOWN]
    ser = np.sort(test.series.unique()); res = []
    for i in range(0, len(ser), 250):
        c, f = F.windows(test, full, HIST[v], ser[i:i + 250])
        p = pipe.predict_df(c, future_df=f, id_column="series", timestamp_column="dt", target="target",
                            prediction_length=1, quantile_levels=F.QL, batch_size=a.pred_bs)
        p = p.rename(columns={"timestamp": "dt"}) if "timestamp" in p.columns else p
        p["series"] = p.series.str.split("|").str[0]; res.append(p)
        print(v, "chunk", i // 250 + 1, "of", -(-len(ser) // 250), round(time.time() - t0), "s", flush=True)
    out = pd.concat(res, ignore_index=True); out.to_parquet(path, index=False)
    print(v, "pred done", len(out), "rows", round(time.time() - t0), "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel"); ap.add_argument("work")
    ap.add_argument("--stage", required=True); ap.add_argument("--variants", default="")
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--pred_bs", type=int, default=1024)
    a = ap.parse_args()
    d, full = build(a.panel)
    np.random.seed(0); torch.manual_seed(0)
    for v in a.variants.split(","):
        if a.stage == "fit":
            do_fit(a, full, v)
        else:
            do_pred(a, d, full, v)


if __name__ == "__main__":
    main()
