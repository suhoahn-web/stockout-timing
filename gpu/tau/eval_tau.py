"""Pinball cost vs true demand at 7 taus. usage: eval_tau.py panel pred_dir out_dir"""
import sys, os, numpy as np, pandas as pd
panel, pdir, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
d = pd.read_parquet(panel); d["series"] = d.series.astype(str)
T = d[d.dt >= pd.Timestamp("2025-04-15")][["series", "dt", "demand", "U", "censored"]]
rows, groups = [], {"ZS": {}, "FT": {}}
for v in ["ZS_rec", "ZS_imp28", "FT_rec", "FT_imp28"]:
    f = os.path.join(pdir, v + ".parquet")
    if not os.path.exists(f): print("missing", v); continue
    p = pd.read_parquet(f); p["series"] = p.series.astype(str)
    m = T.merge(p, on=["series", "dt"], how="inner"); assert len(m) == len(p) == len(T), (v, len(m), len(p), len(T))
    y = m.demand.values
    for t in TAUS:
        q = np.clip(m[str(t)].values, 0, None)
        c = t * np.maximum(y - q, 0) + (1 - t) * np.maximum(q - y, 0); h = (y <= q).astype(float)
        g = pd.DataFrame({"series": m.series.values, "c": c, "h": h}).groupby("series")
        groups[v[:2]][f"{v}_{t}"] = g.c.mean(); groups[v[:2]][f"csl_{v}_{t}"] = g.h.mean()
        U = m.U.values == 1
        rows.append(dict(variant=v, tau=t, mean_cost=c.mean(), service_level=h.mean(), mean_q=q.mean(),
                         cost_Udays=c[U].mean(), svc_Udays=h[U].mean(), n_days=len(c), n_series=m.series.nunique()))
for gname, cols in groups.items():
    if not cols: continue
    df = pd.DataFrame(cols); df.index.name = "series"
    vs = sorted({k.rsplit("_", 1)[0] for k in cols if not k.startswith("csl_")})
    order = [f"{v}_{t}" for v in vs for t in TAUS] + [f"csl_{v}_{t}" for v in vs for t in TAUS]
    df[order].to_csv(os.path.join(out, f"per_series_tau_{gname}.csv"))
S = pd.DataFrame(rows); S.to_csv(os.path.join(out, "summary_tau.csv"), index=False)
for a, b in [("ZS_imp28", "ZS_rec"), ("FT_imp28", "FT_rec")]:
    if {a, b} <= set(S.variant):
        x = S[S.variant == a].set_index("tau").mean_cost; y = S[S.variant == b].set_index("tau").mean_cost
        print(f"{a} vs {b}: % cost reduction by tau", ((1 - x / y) * 100).round(2).to_dict())
print(S.to_string())
