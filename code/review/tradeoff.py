"""Review 2-4: inventory-service trade-off (Trapero et al. 2024, Fig. 9 style). For each method the 7 tau give 7 points of
(mean stock = mean order quantity q, achieved cycle service level CSL, fill rate). Interpolated mean stock needed to reach
CSL 0.80/0.85/0.90 and fill rate 0.95/0.97 (linear in tau order; NaN if never reached). Calib s0, s1 and NB s0."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import numpy as np, pandas as pd
M = _ROOT + "/results/maintable/"; O = _ROOT + "/results/review/"
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
pts = []
for f in ["calib_s0", "calib_s1", "nb_s0"]:
    Q = pd.read_parquet(M + f + ".q.parquet"); QL = pd.read_parquet(M + "tkflog/" + f + ".q.parquet")
    assert (Q.series.values == QL.series.values).all()
    D = Q.demand.values
    meths = sorted({c.rsplit("_", 1)[0] for c in Q.columns if c not in ("series", "demand")}) + ["TKFlog"]
    for m in meths:
        for tau in TAUS:
            src = QL if m == "TKFlog" else Q
            if f"{m}_{tau}" not in src: continue
            q = src[f"{m}_{tau}"].values
            pts.append(dict(panel=f, method=m, tau=tau, mean_q=q.mean(), csl=(D <= q).mean(), fill=np.minimum(q, D).sum() / D.sum(),
                            mean_leftover=np.maximum(q - D, 0).mean(), mean_short=np.maximum(D - q, 0).mean()))
P = pd.DataFrame(pts); P.to_csv(O + "tradeoff_points.csv", index=False)
out = []
for (f, m), g in P.groupby(["panel", "method"]):
    g = g.sort_values("tau")
    r = dict(panel=f, method=m)
    for tgt in [0.8, 0.85, 0.9]:
        r[f"q_at_csl{tgt}"] = np.interp(tgt, g.csl, g.mean_q, left=np.nan, right=np.nan) if g.csl.is_monotonic_increasing else np.nan
        r[f"left_at_csl{tgt}"] = np.interp(tgt, g.csl, g.mean_leftover, left=np.nan, right=np.nan) if g.csl.is_monotonic_increasing else np.nan
    for tgt in [0.9, 0.95, 0.97]:
        r[f"q_at_fill{tgt}"] = np.interp(tgt, g.fill, g.mean_q, left=np.nan, right=np.nan) if g.fill.is_monotonic_increasing else np.nan
        r[f"left_at_fill{tgt}"] = np.interp(tgt, g.fill, g.mean_leftover, left=np.nan, right=np.nan) if g.fill.is_monotonic_increasing else np.nan
    r["max_csl"] = g.csl.max(); r["max_fill"] = g.fill.max()
    out.append(r)
T = pd.DataFrame(out); T.to_csv(O + "tradeoff_interp.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False))
print(P[P.method.isin(["ORA", "U2", "TKFlog", "TKF", "U0", "M1"]) & (P.panel == "calib_s0")].round(3).to_string(index=False))
