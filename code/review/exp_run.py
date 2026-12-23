"""Review follow-up experiments (design: results/review/DESIGN.md). One LightGBM/TKF run per (panel variant, seed).
Panels (calibrated stocking rule unless PANEL=nb):
  VARIANT=none     identical to code/maintable/main_table.py panels (frn_semisyn_nb.build)
  VARIANT=r1/r10   truth NB size 1 / 10 instead of 3 (imputation keeps size 3)       -> review 1-4 (i)
  VARIANT=shift    on days with demand above its mean (D > mu) the intraday shape is tilted towards early hours
                   (weights exp(-h/15), renormalised): stockout days have a different shape than the average profile -> 1-4 (ii)
  VARIANT=restock  supply-side stockouts as in the real data (review 2-2): if the previous day ended out of stock,
                   with prob P_NODEL=0.05 nothing is delivered (stock 0 all day) and with prob P_DELAY=0.045 the delivery
                   arrives late (first in-stock hour drawn from the real 06h-restock distribution; demand before it is lost)
Methods (LightGBM global quantile, same features/hyper-parameters as main_table.py unless noted):
  ORA, M1, U0, U2 as main_table.py (U2 with rho0 = RHO0, default 0.15)
  U2ra     U2 but recovery uses rho_all = profile share of ALL in-stock hours (uses restocked hours)       -> 2-2 (ii)
  ALLREC   recover EVERY stockout day by sales/max(rho,0.01), capped at 5x the uncensored p99 (no rho0, no imputation)
  ALLIMP   conditional NB imputation on EVERY stockout day, ignoring the hour (level from non-stockout days)
  MIG      Migueis et al. (2022): L2 LightGBM trained on non-stockout days predicts stockout days; target max(pred, sales)
  U2r<x>   U2 with rho0 = x (e.g. U2r0.05)                                                                       -> 1-5
  TKF, TKFlog (code/tobit/tkf_panel.py)
Outputs <out>.csv, <out>.rows.parquet (daily true cost per method x tau, series, U_day, cens_day), <out>.q.parquet, <out>.panel_stats.csv"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, os, time
seed = int(sys.argv[1]); out = sys.argv[2]
PANEL = os.environ.get("PANEL", "calib"); VARIANT = os.environ.get("VARIANT", "none")
if PANEL == "calib":
    os.environ["STOCK_MIN"] = "0.5"; os.environ["STOCK_ABS"] = "0.5"
sys.path.insert(0, _ROOT + "/code/frn"); sys.path.insert(0, _ROOT + "/code/tobit")
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import nbinom
import frn_pilot as fp
import frn_semisyn_nb as sn
from tkf_panel import predict_panel
TAUS = [float(x) for x in os.environ.get("TAUS", "0.5,0.6,0.7,0.8,0.9,0.95,0.99").split(",")]
METHODS = os.environ.get("METHODS", "ORA,U0,U2,TKF,TKFlog").split(",")
RHO0 = float(os.environ.get("RHO0", "0.15")); R = 3.0
hcols = [f"h{h}" for h in range(16)]; scols = [f"s{h}" for h in range(16)]
t0 = time.time()

def build_variant(df, seed):
    """copy of frn_semisyn_nb.build with the variant switches (VARIANT=none never reaches this function)."""
    rng = np.random.default_rng(seed)
    df = fp.recover(df)
    P = pd.Series(np.where(df.censored == 1, df.recovered, df.sales), index=df.index)
    P = P.fillna(P.groupby(df.series).transform("median")).fillna(0)
    lvl = P.groupby(df.series).transform(lambda x: x.rolling(15, center=True, min_periods=1).mean())
    dow = df.dt.dt.dayofweek
    f = (P / lvl.replace(0, np.nan)).groupby([df.series, dow]).transform("mean").fillna(1).clip(0.3, 3)
    mu = np.maximum((lvl * f).values, 0.05)
    r = {"r1": 1.0, "r10": 10.0}.get(VARIANT, 3.0)
    D = rng.negative_binomial(r, r / (r + mu)).astype(float)
    own = df[hcols].values; tot = own.sum(1)
    okday = (df.censored.values == 0) & (tot > 0)
    shape = np.empty_like(own, dtype=float)
    for s, idx in df.groupby("series").indices.items():
        good = idx[okday[idx]]
        if len(good) == 0:
            shape[idx] = 1 / 16; continue
        pick = rng.choice(good, len(idx))
        shape[idx] = own[pick] / tot[pick][:, None]
    if VARIANT == "shift":
        w = np.exp(-np.arange(16) / 15.0); hi = D > mu
        sh = shape[hi] * w[None, :]; shape[hi] = sh / np.maximum(sh.sum(1, keepdims=True), 1e-12)
    out = df[["series", "dt"] + [c for c in df.columns if c not in hcols + ["series", "dt", "recovered", "rec_ok"]]].copy()
    out["demand"] = D
    sales = np.zeros(len(out)); stock = np.zeros(len(out)); delay = np.zeros(len(out), int)  # delay: first in-stock hour
    saf = dict(zip(out.series.unique(), rng.uniform(0, 1.2, out.series.nunique())))
    fi = np.load(_ROOT + "/work/restock_first_in.npy"); rr = np.random.default_rng(10_000 + seed)
    for s, idx in out.groupby("series").indices.items():
        d = D[idx]; sl = np.zeros(len(idx)); st = np.zeros(len(idx)); dl = np.zeros(len(idx), int)
        prev_out = False
        for i in range(len(idx)):
            base = sl[max(0, i - 28):i].mean() if i >= 7 else d[:7].mean()
            st[i] = max(np.round(base * (1 + saf[s]), 1), sn.STOCK_MIN * (sl[max(0, i - 90):i].mean() if i >= 7 else d[:7].mean()) + sn.STOCK_ABS)
            if VARIANT == "restock" and prev_out:
                u = rr.uniform()
                if u < 0.05: dl[i] = 16                     # no delivery: out all day
                elif u < 0.095: dl[i] = int(rr.choice(fi))  # late delivery
            avail_d = d[i] * (shape[idx[i], dl[i]:].sum() if dl[i] < 16 else 0.0)
            sl[i] = min(avail_d, st[i]) if dl[i] > 0 else min(d[i], st[i])
            prev_out = (d[i] > st[i] + 1e-9) or dl[i] > 0 and (dl[i] == 16 or avail_d > st[i] + 1e-9)
        sales[idx] = sl; stock[idx] = st; delay[idx] = dl
    # hourly sales and stock status
    Dh = shape * D[:, None]
    Dh_av = np.where(np.arange(16)[None, :] >= delay[:, None], Dh, 0.0)
    cum = np.cumsum(Dh_av, 1); capd = np.minimum(cum, stock[:, None])
    hourly = np.diff(np.concatenate([np.zeros((len(out), 1)), capd], 1), axis=1)
    depleted = cum >= stock[:, None] - 1e-9
    # out-of-stock in hour h: before delivery, or the stock is used up by the end of hour h while demand exceeded it
    D_exceeds = (Dh_av.sum(1) > stock + 1e-9)[:, None]
    status = (np.arange(16)[None, :] < delay[:, None]) | (depleted & D_exceeds)
    cens = status.any(1).astype(int)
    so = np.where(cens == 1, status.argmax(1), 16)
    for j, c in enumerate(hcols):
        out[c] = hourly[:, j]
    for j, c in enumerate(scols):
        out[c] = status[:, j].astype(np.int8)
    out["sales"] = sales; out["censored"] = cens; out["so_hour"] = so; out["delay"] = delay
    return out

raw = pd.read_parquet(_ROOT + "/data/frn_sub.parquet")
if VARIANT == "none":
    panel = sn.build(raw, seed)
    st = (np.arange(16)[None, :] >= panel.so_hour.values[:, None]).astype(np.int8)
    for j, c in enumerate(scols): panel[c] = st[:, j]
    panel["delay"] = 0
else:
    panel = build_variant(raw, seed)
df = fp.recover(panel).sort_values(["series", "dt"]).reset_index(drop=True)
cens = df.censored.values == 1; s = df.sales.values; g = df.series.values
# profile and rho / rho_all (same profile as fp.recover)
tr0 = (df.dt < fp.SPLIT) & (df.censored == 0)
prof = df[tr0].groupby("series")[hcols].sum(); prof = prof.div(prof.sum(1).replace(0, np.nan), axis=0).fillna(1 / 16)
PR = prof.loc[df.series].values
rho = np.where(cens, np.concatenate([np.zeros((len(PR), 1)), np.cumsum(PR, 1)], 1)[np.arange(len(PR)), df.so_hour.clip(0, 16).values], 1.0)
rho_all = np.where(cens, (PR * (df[scols].values == 0)).sum(1), 1.0)
capv = df[tr0].groupby("series").sales.quantile(0.99).reindex(df.series).values * 5
capv = np.where(np.isfinite(capv), capv, np.inf)
def recov(r_, rho0):
    rec = np.where(cens, s / np.where(r_ >= rho0, r_, np.nan), s)
    rec = np.where(np.isfinite(rec), np.maximum(rec, s), np.nan)
    return np.minimum(rec, capv)
rec15 = recov(rho, 0.15)
assert np.allclose(np.nan_to_num(rec15, nan=-1), np.nan_to_num(df.recovered.values, nan=-1)), "recovery mismatch with fp.recover"
start = df.dt.min() + pd.Timedelta(days=28)
tr = ((df.dt >= start) & (df.dt < fp.SPLIT)).values; te = (df.dt >= fp.SPLIT).values
d_te = df.demand.values[te]
U15 = cens & ~np.isfinite(rec15)
stats = dict(panel=PANEL, variant=VARIANT, seed=seed, cens=cens.mean(), U=U15.mean(), U_share_of_cens=U15.sum() / cens.sum(),
             U_sales_over_demand=s[U15].sum() / df.demand.values[U15].sum(), U_zero_sales=(s[U15] <= 0).mean(),
             restocked_share_of_U=((df[scols].values == 0) & (np.arange(16)[None, :] > df.so_hour.values[:, None])).any(1)[U15].mean(),
             U_under_rho_all=(cens & (rho_all < 0.15)).mean(), no_delivery=(df.delay.values == 16).mean(), late_delivery=((df.delay.values > 0) & (df.delay.values < 16)).mean())
pd.DataFrame([stats]).to_csv(out + ".panel_stats.csv", index=False); print(stats, flush=True)
_m = (df.dt < fp.SPLIT).values
pd.DataFrame({"u_full": pd.Series(U15[_m]).groupby(g[_m]).mean(),
              "scale": pd.Series(s[_m & ~cens]).groupby(g[_m & ~cens]).mean()}).to_csv(out + ".series_stats.csv")

def lvl28(x):
    ser = pd.Series(x).groupby(g)
    m = ser.transform(lambda z: z.shift(1).rolling(28, min_periods=3).mean())
    return np.maximum(m.fillna(pd.Series(x).groupby(g).transform("mean")).fillna(0.5).values, 0.05)
def drawer(m, rs):
    p = R / (R + m); Fs = nbinom.cdf(np.floor(s), R, p); rng = np.random.default_rng(rs)
    def draw():
        u = Fs + rng.uniform(size=len(s)) * (1 - Fs)
        return np.maximum(nbinom.ppf(np.minimum(u, 1 - 1e-12), R, p), np.floor(s) + 1)
    return draw
def fit_w(X_tr, y_tr, w_tr, X_te, tau):   # identical to main_table.fit_w
    a = np.maximum(X_tr["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    b = np.maximum(X_te["rm28"].fillna(X_tr["rm28"].median()).values, 0.05)
    yn = y_tr / a; init = np.quantile(yn, tau)
    prm = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
               feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
    bst = lgb.train(prm, lgb.Dataset(X_tr, yn, weight=w_tr, init_score=np.full(len(yn), init)), num_boost_round=400)
    return np.maximum((bst.predict(X_te) + init) * b, 0)

def imput_setup(rec, Umask, seed_off):
    """U2-type: known days use rec (or sales), Umask days imputed by truncated NB around the trailing-28-day level."""
    base = np.where(np.isfinite(rec), rec, s)
    m28 = lvl28(np.where(Umask, np.nan, base)); dr = drawer(m28, seed_off + seed)
    EU = np.mean([dr() for _ in range(20)], axis=0)
    hist = np.where(Umask, EU, base)
    col = f"h_{seed_off}"; df[col] = hist
    return col, base, dr
rows = []; QS = {"series": g[te], "U_day": U15[te], "cens_day": cens[te]}; QQ = {"series": g[te], "demand": d_te}
def record(name, tau, q):
    cost = tau * np.maximum(d_te - q, 0) + (1 - tau) * np.maximum(q - d_te, 0)
    rows.append(dict(panel=PANEL, variant=VARIANT, seed=seed, tau=tau, method=name, cost=cost.mean(), csl=(d_te <= q).mean(),
                     mean_q=q.mean(), fill=np.minimum(q, d_te).sum() / d_te.sum(), cost_Uday=cost[U15[te]].mean(), cost_unc=cost[~cens[te]].mean()))
    QS[f"{name}_{tau}"] = cost; QQ[f"{name}_{tau}"] = q
    print({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in rows[-1].items()}, f"{time.time()-t0:.0f}s", flush=True)
def save():
    pd.DataFrame(rows).to_csv(out + ".csv", index=False); pd.DataFrame(QS).to_parquet(out + ".rows.parquet"); pd.DataFrame(QQ).to_parquet(out + ".q.parquet")

for nm, lg in (("TKF", False), ("TKFlog", True)):
    if nm in METHODS:
        dd, qk = predict_panel(df[["series", "dt", "sales", "censored"]], fp.SPLIT, TAUS, log=lg)
        assert (dd.series.values == g).all()
        for tau in TAUS: record(nm, tau, qk[f"{nm}_{tau}"].values[te])
        save()

# prepare method-specific (history column, training index/targets/weights)
specs = {}
for m in METHODS:
    if m in ("TKF", "TKFlog"): continue
    if m == "ORA":
        df["h_ora"] = df.demand.values; specs[m] = ("h_ora", np.where(tr)[0], df.demand.values[tr], None, None)
    elif m == "M1":
        specs[m] = ("sales", np.where(tr)[0], s[tr], None, None)
    elif m == "U0":
        keep = tr & (~cens | np.isfinite(rec15)); df["h_u0"] = np.where(np.isfinite(rec15), rec15, s)
        specs[m] = ("h_u0", np.where(keep)[0], rec15[keep], None, None)
    elif m.startswith("U2"):
        if m == "U2": rec = rec15
        elif m == "U2ra": rec = recov(rho_all, 0.15)
        elif m.startswith("U2r"): rec = recov(rho, float(m[3:]))
        Um = cens & ~np.isfinite(rec)
        col, base, dr = imput_setup(rec, Um, 100 if m == "U2" else 400 + 7 * len(specs))
        specs[m] = (col, None, base, Um, dr)
    elif m == "ALLREC":
        rec = np.minimum(np.where(cens, np.maximum(s / np.maximum(rho, 0.01), s), s), capv); rec = np.where(np.isfinite(rec), rec, s)
        df["h_allrec"] = rec; specs[m] = ("h_allrec", np.where(tr)[0], rec[tr], None, None)
    elif m == "ALLIMP":
        col, base, dr = imput_setup(np.where(cens, np.nan, s), cens, 300)
        specs[m] = (col, None, s, cens, dr)
    elif m == "MIG":
        Fs_ = fp.make_features(df, "sales"); ok = tr & ~cens
        prm = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                   bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
        bst = lgb.train(prm, lgb.Dataset(Fs_[ok], s[ok]), num_boost_round=400)
        pred = np.maximum(bst.predict(Fs_), 0)
        y = np.where(cens, np.maximum(pred, s), s); df["h_mig"] = y
        specs[m] = ("h_mig", np.where(tr)[0], y[tr], None, None)
        print("MIG: mean target on stockout days", y[cens & tr].mean().round(3), "true", df.demand.values[cens & tr].mean().round(3), flush=True)
F = {}
for tau in TAUS:
    for m, (col, idx, y, Um, dr) in specs.items():
        if col not in F: F[col] = fp.make_features(df, col)
        X = F[col]
        if Um is None:
            q = fp.fit_predict(X.iloc[idx], y, X[te], tau)
        else:
            ik = np.where(tr & ~Um)[0]; iu = np.where(tr & Um)[0]
            Xs = [X.iloc[ik]]; ys = [y[ik]]; ws = [np.ones(len(ik))]
            for k in range(5):
                Xs.append(X.iloc[iu]); ys.append(dr()[iu]); ws.append(np.full(len(iu), 0.2))
            q = fit_w(pd.concat(Xs), np.concatenate(ys), np.concatenate(ws), X[te], tau)
        record(m, tau, q); save()
print("done", f"{time.time()-t0:.0f}s")
