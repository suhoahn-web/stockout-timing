"""Why do real-data tau=0.9 forecasts reach a measured service level of 0.96-0.98?
Decompose  measured SL (uncensored test days, truth = sales) - tau
        =  [estimated SL over ALL test days - tau]            (forecast bias: the forecast itself is too high)
         + [measured SL on uncensored days - SL over all days] (evaluation bias: the days we can score are low-demand days)
SL over all days is estimated by day type:
  unc   (no stockout)                : exact, D = sales
  late  (stockout, so_hour >= 12)     : D ~ recovered (intraday profile)
  early (stockout, so_hour < 12, recoverable): D ~ recovered
  U     (unrecoverable opening stockout): q < sales is a sure miss; otherwise P(D <= q | D > sales) under the same
        Gamma(k=3, trailing-28 level) used for imputation; bounds: all unknown = miss / all = hit.
Sensitivity: recovered / 0.9515 (real pseudo-stockout check, recval2.csv: recovery under-states demand by ~5%).
The estimator is validated on the calibrated semi-synthetic panel, where the true SL is known.
Outputs: results/weak/decomp_real.csv, decomp_calib.csv, daytype_real.csv, daytype_calib.csv"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import numpy as np, pandas as pd
from scipy.stats import gamma as G
W = _ROOT + "/work/"; O = _ROOT + "/results/weak/"; K = 3.0; RECBIAS = 0.9515

def analyse(Q, methods, taus, truth=None):
    c = Q.censored.values == 1; ok = Q.rec_ok.values == 1; h = Q.so_hour.values
    types = {"unc": ~c, "late": c & ok & (h >= 12), "early": c & ok & (h < 12), "U": c & ~ok}
    s = Q.sales.values; r = Q.recovered.values; th = Q.lvl28.values / K
    rows, drows = [], []
    for meth in methods:
        for tau in taus:
            q = Q[f"q_{meth}_{tau}"].values
            Fs = G.cdf(s, K, scale=th); Fq = G.cdf(np.maximum(q, s), K, scale=th)
            pU = np.where(q < s, 0.0, (Fq - Fs) / np.maximum(1 - Fs, 1e-12))
            cov = {"unc": (s <= q), "late": (r <= q), "early": (r <= q), "U": pU}
            cov_s = {"unc": (s <= q), "late": (r / RECBIAS <= q), "early": (r / RECBIAS <= q), "U": pU}
            sure = (q < s)
            est = sum(np.where(types[k], cov[k], 0).sum() for k in types) / len(q)
            est_s = sum(np.where(types[k], cov_s[k], 0).sum() for k in types) / len(q)
            known = np.where(types["unc"], s <= q, 0).sum() + np.where(types["late"] | types["early"], r <= q, 0).sum()
            lo = known / len(q); hi = (known + (types["U"] & ~sure).sum()) / len(q)
            meas = (s[~c] <= q[~c]).mean()
            d = dict(method=meth, tau=tau, measured_SL_unc=meas, est_SL_all=est, est_SL_all_recbias=est_s,
                     est_lo_U=lo, est_hi_U=hi, forecast_bias=est - tau, evaluation_bias=meas - est,
                     share_eval_bias=(meas - est) / (meas - tau) if meas != tau else np.nan,
                     measured_SL_late=(r[types["late"]] <= q[types["late"]]).mean(), mean_q=q.mean())
            if truth is not None:
                tS = (truth <= q).mean(); d.update(true_SL_all=tS, true_forecast_bias=tS - tau, true_evaluation_bias=meas - tS,
                                                   est_error=est - tS, true_SL_unc=(truth[~c] <= q[~c]).mean(),
                                                   true_SL_late=(truth[types["late"]] <= q[types["late"]]).mean())
            rows.append(d)
            for k, m in types.items():
                dr = dict(method=meth, tau=tau, daytype=k, share_days=m.mean(), est_SL=np.mean(cov[k][m]) if m.any() else np.nan,
                          sure_miss=np.mean(sure[m]), share_of_all_misses_est=np.sum(1 - np.asarray(cov[k], float)[m]) / max(
                              sum(np.sum(1 - np.asarray(cov[j], float)[types[j]]) for j in types), 1e-9))
                if truth is not None:
                    dr.update(true_SL=np.mean(truth[m] <= q[m]), true_share_of_misses=np.sum(truth[m] > q[m]) / max(np.sum(truth > q), 1),
                              rec_over_truth=(np.sum(r[m]) / np.sum(truth[m])) if k in ("late", "early") else np.nan)
                drows.append(dr)
    return pd.DataFrame(rows), pd.DataFrame(drows)

Q = pd.read_parquet(W + "real_bins.q.parquet")
a, b = analyse(Q, ["M1", "U0", "U2_28"], [0.8, 0.9, 0.95]); a.to_csv(O + "decomp_real.csv", index=False); b.to_csv(O + "daytype_real.csv", index=False)
print(a.round(3).to_string()); print(b[b.tau == 0.9].round(3).to_string())
try:
    Qc = pd.read_parquet(W + "calib_bins.q.parquet")
    taus = sorted({float(k.split("_")[-1]) for k in Qc.columns if k.startswith("q_U2_")})
    a, b = analyse(Qc, ["ORA", "M1", "U0", "U2"], taus, truth=Qc.demand.values)
    a.to_csv(O + "decomp_calib.csv", index=False); b.to_csv(O + "daytype_calib.csv", index=False)
    print(a.round(3).to_string()); print(b[b.tau == 0.9].round(3).to_string())
except FileNotFoundError:
    print("calib not yet")
