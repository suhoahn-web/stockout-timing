"""Apply the Tobit Kalman filter baseline (Trapero et al., 2024, IJF) series by series to a daily panel.
Model: local level + fixed day-of-week effect (Trapero's case study used a local level; daily fresh-food sales have a
strong weekly cycle, and Trapero et al. note the TKF accepts seasonality in the state space form).
Observation y_t = daily sales; censored (Tobit, upper) on stockout days with censoring level S_t = y_t.
Variances (Q_level, H) by maximum likelihood (Eq. 15) on the training period only; then the filter runs through the
test period with fixed parameters, giving the one-step-ahead predictive N(f_t, F_t) for every day (uses data up to t-1,
same information set as the LightGBM lags). Quantile forecast q_t = max(0, f_t + z_tau sqrt(F_t)) (Eq. 16).
KF variant: the same model with censoring ignored (plain Kalman filter on sales) to isolate the Tobit correction.
Function predict_panel(df, split, taus) -> DataFrame of quantile columns aligned with df (sorted by series, dt).
log=True (appendix variant TKFlog/KFlog): the same filter on x_t = log(1 + y_t), censored at log(1 + sales) on stockout
days, i.e. a censored log-normal (log1p) demand model. Trapero et al. (2024) use Gaussian errors on the raw scale and
state (Sec. 8) that other parametric distributions can be accommodated; the log scale is the standard way to keep a
Gaussian state space model non-negative and right-skewed. Quantiles are invariant under the monotone back-transform,
so q_t = expm1(f_t + z_tau sqrt(F_t)) exactly (no bias correction needed for quantiles)."""
import math, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import norm
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from tkf import tkfv_run, tkfv_fit, ll_dow_system, VAR

VARIANT = VAR["mixed"]

def one_series(args):
    y, cens, dow, ntr, log = args
    y = y.astype(float); n = len(y)
    if log:
        y = np.log1p(np.maximum(y, 0))
    T, Z, qidx = ll_dow_system(np.concatenate([dow, [(dow[-1] + 1) % 7]]))
    s2 = max(np.var(y[:ntr]), 0.05)
    a0 = np.zeros(7); a0[0] = y[:min(14, ntr)].mean()
    P0 = np.diag([s2 * 10] + [s2] * 6)
    out = {}
    for name, use_cens in (("TKF", True), ("KF", False)):
        S = np.where(cens & use_cens, y, np.inf)
        x0 = np.array([math.log(s2) - 4, math.log(s2)])
        lp, nll = tkfv_fit(y[:ntr], S[:ntr], T, Z[:ntr + 1], qidx, a0, P0, VARIANT, 14, x0, 400)
        Qm = np.zeros((7, 7)); Qm[0, 0] = math.exp(lp[0])
        _, fp, Fp = tkfv_run(y, S, T, Z, Qm, math.exp(lp[1]), a0, P0, VARIANT, 0)
        out[name] = (fp[:n], np.sqrt(Fp[:n]), lp)
    return out

def predict_panel(df, split, taus, procs=4, log=False, tag=""):
    df = df.sort_values(["series", "dt"]).reset_index(drop=True)
    jobs, idxs = [], []
    for s, idx in df.groupby("series", sort=False).indices.items():
        idx = np.sort(idx); d = df.iloc[idx]
        ntr = int((d.dt < split).sum())
        jobs.append((d.sales.values, d.censored.values == 1, d.dt.dt.dayofweek.values, ntr, log)); idxs.append(idx)
    with Pool(procs) as p:
        res = p.map(one_series, jobs, chunksize=8)
    out = pd.DataFrame(index=df.index)
    for name in ("TKF", "KF"):
        lab = name + ("log" if log else "") + tag
        f = np.empty(len(df)); sd = np.empty(len(df)); par = []
        for idx, r in zip(idxs, res):
            f[idx], sd[idx], lp = r[name]; par.append(lp)
        out[f"{lab}_mean"] = f; out[f"{lab}_sd"] = sd
        for tau in taus:
            qq = f + norm.ppf(tau) * sd
            out[f"{lab}_{tau}"] = np.maximum(np.expm1(qq) if log else qq, 0)
        par = np.array(par); print(lab, "median log(Q/H)", np.median(par[:, 0] - par[:, 1]).round(2), flush=True)
    return df, out
