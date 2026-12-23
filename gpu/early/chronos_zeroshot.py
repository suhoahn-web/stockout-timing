"""Chronos-2 zero-shot, 1-day-ahead rolling forecasts on the bias-free semi-synthetic panel.

Variants (what the model sees as history):
  CZ_naive  : target = observed sales (censored)
  CZ_rec    : target = profile-recovered demand (M3a-style input)
  CZ_cov    : target = sales, plus PAST-only covariates censored flag and stockout hour
              (lets the foundation model use stockout timing without any preprocessing)
  CZ_oracle : target = true demand (upper bound, not available in practice)
All variants also get known covariates (discount, activity, holiday, temperature, precipitation)
for past and future.

Usage: python chronos_zeroshot.py semisyn_nb_s0.parquet out_dir [--variants CZ_naive,CZ_rec,...]
       [--ctx 512] [--model amazon/chronos-2] [--max_days N for a quick test]
Output: out_dir/<variant>.parquet with columns series, dt, q0.8, q0.9, q0.95 (+ all levels returned)
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch

SPLIT = pd.Timestamp("2025-04-15")
KNOWN = ["discount", "activity_flag", "holiday_flag", "avg_temperature", "precpt"]


def load_pipeline(name):
    from chronos import Chronos2Pipeline  # chronos-forecasting >= 2.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return Chronos2Pipeline.from_pretrained(name, device_map=dev), dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel"); ap.add_argument("out")
    ap.add_argument("--variants", default="CZ_naive,CZ_rec,CZ_cov,CZ_oracle")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--model", default="amazon/chronos-2")
    ap.add_argument("--max_days", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_parquet(a.panel).sort_values(["series", "dt"]).reset_index(drop=True)
    df["rec_in"] = df.recovered.fillna(df.sales)
    df["so_hour_f"] = df.so_hour.astype(float)
    df["censored_f"] = df.censored.astype(float)
    df["series"] = df.series.astype(str)
    pipe, dev = load_pipeline(a.model)
    print("device", dev, flush=True)
    days = sorted(df.dt[df.dt >= SPLIT].unique())
    if a.max_days:
        days = days[: a.max_days]
    tgt = {"CZ_naive": "sales", "CZ_rec": "rec_in", "CZ_cov": "sales", "CZ_oracle": "demand"}
    for v in a.variants.split(","):
        path = os.path.join(a.out, f"{v}.parquet")
        if os.path.exists(path):
            print("skip", v); continue
        t0 = time.time(); res = []
        for d in days:
            ctx = df[(df.dt < d) & (df.dt >= d - pd.Timedelta(days=a.ctx))]
            fut = df[df.dt == d]
            cols = ["series", "dt", tgt[v]] + KNOWN + (["censored_f", "so_hour_f"] if v == "CZ_cov" else [])
            c = ctx[cols].rename(columns={tgt[v]: "target"})
            f = fut[["series", "dt"] + KNOWN]
            p = pipe.predict_df(c, future_df=f, id_column="series", timestamp_column="dt",
                                target="target", prediction_length=1,
                                quantile_levels=[0.5, 0.7, 0.8, 0.9, 0.95])
            p = p.rename(columns={"timestamp": "dt"}) if "timestamp" in p.columns else p
            res.append(p)
        out = pd.concat(res, ignore_index=True)
        out.to_parquet(path, index=False)
        print(v, "done", len(out), "rows", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
