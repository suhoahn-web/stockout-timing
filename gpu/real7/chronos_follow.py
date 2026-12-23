"""Chronos-2 follow-up runs (real panel or calibrated semi-synthetic panel), one model per process.

python chronos_follow.py <panel> <work> --stage {fit,pred} --name NAME --hist COL
       [--ft_lvl COL --ft_dist {gamma,nb}] [--ctx N] [--series_n N] [--ckpt NAME] [--steps 2000]
--hist accepts any panel column, plus derived ones:
  y_impK<k>      real panel: y_rec, U days = Gamma(shape k, mean lvl28) mean truncated to > sales   (block D)
  y_rec_noise    calib: y_rec x U(0.8,1.2) on recoverable censored days (seed 11)                    (block E)
  y_imp28_noise  calib: y_rec_noise, U days = y_imp28                                                 (block E)
  draw<j>        calib: one stochastic history (block B, seed 1000+j): recoverable censored days =
                 recovered*exp(e), e ~ N(log bias_band, sd_band), band by observed share = sales/recovered
                 (bands .15/.3/.5/.7/.9/1, sd .55/.46/.34/.21/.10/.0, bias .93/.98/.99/1/1/1 from the LightGBM
                 pseudo-censoring study); U days = NB(r=3, mean lvl28) truncated to > floor(sales).
Fine-tuning (stage fit): targets y_rec with U days NaN (excluded from loss); with --ft_lvl, U-day targets are a
fresh draw per sampled window from the truncated --ft_dist distribution with mean --ft_lvl (gamma K=3 / NB r=3).
"""
import argparse, os, time, json
import numpy as np, pandas as pd, torch
from scipy.stats import gamma, nbinom
from scipy.special import gammaincc
import chronos_ft2 as F

R = 3.0
BANDS = np.array([0.15, 0.3, 0.5, 0.7, 0.9, 1.0 + 1e-9])
SD = np.array([0.55, 0.46, 0.34, 0.21, 0.10, 0.0]); BIAS = np.array([0.93, 0.98, 0.99, 1.0, 1.0, 1.0])


def derive(d, col):
    s = d.sales.values; U = d.U.values.astype(bool); recd = (d.censored.values == 1) & (d.rec_ok.values == 1)
    if col.startswith("y_impK"):
        K = float(col[6:]); mu = d.lvl28.values; th = mu / K
        cm = np.maximum(mu * gammaincc(K + 1, s / th) / np.maximum(gammaincc(K, s / th), 1e-12), s)
        return np.where(U, cm, d.y_rec.values)
    if col in ("y_rec_noise", "y_imp28_noise"):
        f = np.random.default_rng(11).uniform(0.8, 1.2, len(d))
        yr = np.where(recd, np.maximum(d.y_rec.values * f, s), d.y_rec.values)
        return yr if col == "y_rec_noise" else np.where(U, d.y_imp28.values, yr)
    if col == "y_inj" or col.startswith("injdraw"):
        # pseudo-censoring on REAL data: 20% of uncensored days in the last 60 history days of each series get a simulated
        # recovered value actual*exp(-e), e ~ N(log bias_band, sd_band), observed share drawn from real recoverable stockouts.
        injm, rec_inj, sobs, b_inj = inject(d)
        if col == "y_inj":
            y = d.y_imp28.values.copy(); y[injm] = rec_inj; return y
        rng = np.random.default_rng(3000 + int(col[7:]))
        sh = np.clip(s / np.maximum(d.recovered.fillna(1).values, 1e-9), 0, 1)
        b = np.minimum(np.searchsorted(BANDS, sh, side="right"), len(BANDS) - 1)
        e = rng.normal(-SD[b] ** 2 / 2, SD[b])
        y = np.where(recd, np.maximum(d.recovered.values * np.exp(e), s), d.y_imp28.values)
        y[U] = trunc_gamma(rng, s[U], d.lvl28.values[U])
        ei = rng.normal(-SD[b_inj] ** 2 / 2, SD[b_inj]); y[injm] = np.maximum(rec_inj * np.exp(ei), sobs)
        return y
    if col.startswith("rdrawm"):
        # real panel: mean-preserving recovery draws on recoverable censored days, U days = Gamma(K=3, mean lvl28) > sales
        rng = np.random.default_rng(2000 + int(col[6:]))
        sh = np.clip(s / np.maximum(d.recovered.fillna(1).values, 1e-9), 0, 1)
        b = np.minimum(np.searchsorted(BANDS, sh, side="right"), len(BANDS) - 1)
        e = rng.normal(-SD[b] ** 2 / 2, SD[b])
        y = np.where(recd, np.maximum(d.recovered.values * np.exp(e), s), d.y_imp28.values)
        y[U] = trunc_gamma(rng, s[U], d.lvl28.values[U])
        return y
    if col.startswith("draw"):
        # draw<j>: original block B. drawm<j>: mean-preserving, e ~ N(-sd^2/2, sd) so E[rec*exp(e)] = rec (= single fill),
        # U days truncated NB draws. drawr<j>: same as drawm but U days fixed at the single conditional mean (y_imp28).
        kind = "m" if col.startswith("drawm") else "r" if col.startswith("drawr") else ""
        rng = np.random.default_rng(1000 + int(col[4 + len(kind):]))
        sh = np.clip(s / np.maximum(d.recovered.fillna(1).values, 1e-9), 0, 1)
        b = np.minimum(np.searchsorted(BANDS, sh, side="right"), len(BANDS) - 1)
        e = rng.normal(np.log(BIAS[b]), SD[b]) if kind == "" else rng.normal(-SD[b] ** 2 / 2, SD[b])
        y = np.where(recd, np.maximum(d.recovered.values * np.exp(e), s), d.y_imp28.values)
        if kind != "r": y[U] = trunc_nb(rng, s[U], d.lvl28.values[U])
        return y
    return d[col].values


def inject(d):
    rng = np.random.default_rng(77); s = d.sales.values
    recd = (d.censored.values == 1) & (d.rec_ok.values == 1) & (d.recovered.values > 0)
    pool = np.clip(s[recd] / d.recovered.values[recd], 0, 1); pool = pool[pool >= 0.15]
    win = (d.censored.values == 0) & (d.dt >= F.SPLIT - pd.Timedelta(days=60)).values & (d.dt < F.SPLIT).values
    injm = win & (rng.random(len(d)) < 0.20)
    sh = rng.choice(pool, injm.sum()); b = np.minimum(np.searchsorted(BANDS, sh, side="right"), len(BANDS) - 1)
    e = rng.normal(np.log(BIAS[b]), SD[b]); act = s[injm]
    sobs = act * sh; rec = np.maximum(act * np.exp(-e), sobs)
    return injm, rec, sobs, b


def trunc_nb(rng, s, m):
    p = R / (R + np.maximum(m, 1e-6)); fl = np.floor(s)
    Fs = nbinom.cdf(fl, R, p); u = Fs + rng.random(len(s)) * (1 - Fs)
    x = nbinom.ppf(np.minimum(u, 1 - 1e-12), R, p)
    return np.maximum(np.where(np.isfinite(x), x, fl + 1), fl + 1)


def trunc_gamma(rng, s, m):
    sc = np.maximum(m, 1e-6) / 3.0; Fs = gamma.cdf(s, 3.0, scale=sc)
    u = Fs + rng.random(len(s)) * (1 - Fs); x = gamma.ppf(np.minimum(u, 1 - 1e-12), 3.0, scale=sc)
    return np.maximum(np.where(np.isfinite(x), x, s), s)


def build(panel, hist):
    d = pd.read_parquet(panel); d["series"] = d.series.astype(str)
    d = d.sort_values(["series", "dt"]).reset_index(drop=True)
    d["hv"] = derive(d, hist).astype("float64")
    r = d.groupby("series").dt.agg(["min", "max"])
    grid = pd.concat([pd.DataFrame({"series": s, "dt": pd.date_range(x["min"], x["max"], freq="D")})
                      for s, x in r.iterrows()], ignore_index=True)
    grid["dt"] = grid.dt.astype(d.dt.dtype)
    full = grid.merge(d, on=["series", "dt"], how="left"); full["U"] = full.U.fillna(0).astype(bool)
    U = d.U.values == 1
    print("rows", len(d), "series", d.series.nunique(), "hist", hist, "mean hist", round(d.hv.mean(), 4),
          "mean hist on U", round(d.hv[U].mean(), 4), "mean y_rec", round(d.y_rec.mean(), 4), flush=True)
    return d, full


class Resampler:
    def __init__(self, inputs, tr, lvl_col, dist, mi=False):
        self.info = {}; self.f = trunc_nb if dist == "nb" else trunc_gamma; self.mi = mi
        g = {s: x for s, x in tr.groupby("series", sort=True)}
        for s, inp in zip(sorted(g), inputs):
            x = g[s]; assert inp["context"].shape[-1] == len(x)
            Um = x.U.values.astype(bool)
            rm = ((x.censored.values == 1) & (x.rec_ok.values == 1)) if mi else np.zeros(len(x), bool)
            sr = x.sales.values[rm]; rv = x.recovered.values[rm]
            b = np.minimum(np.searchsorted(BANDS, np.clip(sr / np.maximum(rv, 1e-9), 0, 1), side="right"), len(BANDS) - 1)
            self.info[id(inp["context"])] = (x.y_rec.values.astype("float64"), Um, x.sales.values[Um].astype("float64"),
                                             x[lvl_col].values[Um].astype("float64"), rm, rv, sr, SD[b])
        self.rng = np.random.default_rng(321); self.n_draws = 0; self.n_miss = 0

    def draw(self, key):
        base, Um, s, lvl, rm, rv, sr, sd = self.info[key]; t = base.copy()
        if Um.any(): t[Um] = self.f(self.rng, s, lvl)
        if rm.any(): t[rm] = np.maximum(rv * np.exp(self.rng.normal(-sd ** 2 / 2, sd)), sr)
        return torch.tensor(t, dtype=torch.float32)

    def install(self):
        from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
        orig = Chronos2Dataset._construct_slice; rs = self

        def wrapped(ds, input_idx):
            if ds.mode != DatasetMode.TRAIN: return orig(ds, input_idx)
            prepared = ds.inputs[input_idx]; key = id(prepared["context"])
            if key not in rs.info:
                rs.n_miss += 1; return orig(ds, input_idx)
            ctx = prepared["context"].clone(); ctx[0] = rs.draw(key)
            tmp = dict(prepared); tmp["context"] = ctx; ds.inputs[input_idx] = tmp
            try: return orig(ds, input_idx)
            finally:
                ds.inputs[input_idx] = prepared; rs.n_draws += 1
        Chronos2Dataset._construct_slice = wrapped


def do_fit(a, full):
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_data_frame
    out = os.path.join(a.work, "ckpt", a.name)
    if os.path.exists(os.path.join(out, "finetuned-ckpt")): print("skip fit", a.name, flush=True); return
    pipe = Chronos2Pipeline.from_pretrained(F.MODEL, device_map=F.device())
    tr = full[full.dt < F.SPLIT].sort_values(["series", "dt"]).reset_index(drop=True)
    x = tr[["series", "dt"] + F.KNOWN].copy(); x["target"] = np.where(tr.U.values, np.nan, tr.y_rec.values)
    inp = from_data_frame(x, target_columns=["target"], prediction_length=1, known_covariates_names=F.KNOWN,
                          id_column="series", timestamp_column="dt")
    rs = None
    if a.ft_lvl:
        rs = Resampler(inp, tr, a.ft_lvl, a.ft_dist, mi=a.ft_mode == "mi"); rs.install()
        k = next(k for k, i in rs.info.items() if i[1].any() and (i[4].any() or a.ft_mode != "mi"))
        base, Um, s, lvl, rm, rv, sr, sd = rs.info[k]; t = rs.draw(k).numpy(); fix = ~Um & ~rm
        if rm.any(): print("mi rec days", int(rm.sum()), "mean draw", round(float(t[rm].mean()), 3), "mean rec", round(float(rv.mean()), 3), flush=True)
        chk = (np.allclose(t[fix], base[fix], equal_nan=True), bool((t[rm] >= sr - 1e-3).all()), bool((t[Um] > s - 1e-3).all()), bool(np.isfinite(t[Um]).all()))
        print("self-test", chk, "mean draw", round(float(t[Um].mean()), 3), "mean lvl", round(float(lvl.mean()), 3), flush=True)
        assert all(chk)
    t0 = time.time()
    pipe.fit(inp, prediction_length=1, finetune_mode="lora", context_length=F.CTX, learning_rate=a.lr, num_steps=a.steps,
             batch_size=a.bs, output_dir=out, logging_steps=100, disable_tqdm=True, seed=0, bf16=False, tf32=False)
    info = dict(name=a.name, ft_mode=a.ft_mode, ft_lvl=a.ft_lvl, ft_dist=a.ft_dist, steps=a.steps, lr=a.lr, batch_size=a.bs, ctx=F.CTX,
                sec=round(time.time() - t0, 1))
    if rs:
        info.update(draws=rs.n_draws, misses=rs.n_miss); assert rs.n_draws > 0 and rs.n_miss == 0
    json.dump(info, open(os.path.join(out, "fit_info.json"), "w")); print("fit done", info, flush=True)


def do_pred(a, d, full):
    from chronos import Chronos2Pipeline
    path = os.path.join(a.work, "pred", f"{a.name}.parquet")
    if os.path.exists(path): print("skip pred", a.name, flush=True); return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    src = os.path.join(a.work, "ckpt", a.ckpt, "finetuned-ckpt") if a.ckpt else F.MODEL
    pipe = Chronos2Pipeline.from_pretrained(src, device_map=F.device()); t0 = time.time()
    test = d[d.dt >= F.SPLIT][["series", "dt"] + F.KNOWN]
    ser = np.sort(test.series.unique())
    if a.series_n: ser = np.sort(np.random.default_rng(0).choice(ser, a.series_n, replace=False))
    if a.add_highU:
        us = d.groupby("series").U.mean(); ser = np.sort(np.union1d(ser, us.index[us > 0.30].values))
    res = []
    for i in range(0, len(ser), 250):
        c, f = F.windows(test, full, "hv", ser[i:i + 250])
        p = pipe.predict_df(c, future_df=f, id_column="series", timestamp_column="dt", target="target",
                            prediction_length=1, quantile_levels=F.QL, batch_size=a.pred_bs)
        p = p.rename(columns={"timestamp": "dt"}) if "timestamp" in p.columns else p
        p["series"] = p.series.str.split("|").str[0]; res.append(p)
        print(a.name, "chunk", i // 250 + 1, "of", -(-len(ser) // 250), round(time.time() - t0), "s", flush=True)
    out = pd.concat(res, ignore_index=True); out.to_parquet(path, index=False)
    print(a.name, "pred done", len(out), "rows", round(time.time() - t0), "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel"); ap.add_argument("work")
    ap.add_argument("--stage", required=True); ap.add_argument("--name", required=True); ap.add_argument("--hist", default="y_rec")
    ap.add_argument("--ft_lvl", default=""); ap.add_argument("--ft_dist", default="nb"); ap.add_argument("--ft_mode", default="")
    ap.add_argument("--add_highU", action="store_true"); ap.add_argument("--ckpt", default="")
    ap.add_argument("--ctx", type=int, default=256); ap.add_argument("--series_n", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--pred_bs", type=int, default=1024)
    a = ap.parse_args(); F.CTX = a.ctx
    d, full = build(a.panel, a.hist)
    np.random.seed(0); torch.manual_seed(0)
    do_fit(a, full) if a.stage == "fit" else do_pred(a, d, full)


if __name__ == "__main__":
    main()
