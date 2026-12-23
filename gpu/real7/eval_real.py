"""Evaluate Chronos-2 on the real FreshRetailNet panel (no true demand on censored days).
Usage: python eval_real.py <real_panel.parquet> <workdir> <out_dir>
Test days dt >= 2025-04-15. Per model and tau in {0.8, 0.9, 0.95}:
  unc  : uncensored test days, truth = sales                         (biased toward low-demand days)
  late : censored, rec_ok==1, so_hour>=12 test days, truth = recovered (biased toward high-demand days)
  lb   : all censored test days, Powell lower bound tau*max(sales - q, 0)
Service (share truth <= q) on unc and late; mean q overall and on U test days.
Everything split by the series' unrecoverable-day share (mean of U over the whole series): <5%, 5-15%, 15-30%, >30%.
"""
import sys, os, json, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

panel, work, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
SPLIT = pd.Timestamp("2025-04-15"); TAUS = [0.8, 0.9, 0.95]
VARS = ["ZS_naive", "ZS_rec", "ZS_imp28", "ZS_impem", "FT_rec", "FT_imp28", "FT_impem"]
P = pd.read_parquet(panel); P["series"] = P.series.astype(str)
ushare = P.groupby("series").U.mean()
# right-closed bins (<=5%, (5,15], (15,30], >30%), matching the LightGBM split (1,185 / 682 / 83 / 50 series)
bucket = pd.cut(ushare, [-1e-9, 0.05, 0.15, 0.30, 1.0], labels=["<5%", "5-15%", "15-30%", ">30%"], right=True)
T = P[P.dt >= SPLIT].copy()
T["bucket"] = bucket.reindex(T.series).values
T["kind_unc"] = T.censored == 0
T["kind_late"] = (T.censored == 1) & (T.rec_ok == 1) & (T.so_hour >= 12)
T["kind_cens"] = T.censored == 1
print("test rows", len(T), "unc", int(T.kind_unc.sum()), "late", int(T.kind_late.sum()), "censored", int(T.kind_cens.sum()),
      "U", int(T.U.sum()), "series per bucket", bucket.value_counts().sort_index().to_dict(), flush=True)

rows, per_unc, per_late, keys = [], {}, {}, None
V = [v for v in VARS if os.path.exists(os.path.join(work, "pred", f"{v}.parquet"))]
for v in V:
    p = pd.read_parquet(os.path.join(work, "pred", f"{v}.parquet")); p["series"] = p.series.astype(str)
    m = T.merge(p[["series", "dt"] + [str(t) for t in TAUS]], on=["series", "dt"], how="inner")
    assert len(m) == len(p) == len(T), (v, len(m), len(p), len(T))
    for t in TAUS:
        q = np.clip(m[str(t)].values, 0, None)
        s = m.sales.values; rc = m.recovered.values
        c_unc = t * np.maximum(s - q, 0) + (1 - t) * np.maximum(q - s, 0)
        c_late = t * np.maximum(rc - q, 0) + (1 - t) * np.maximum(q - rc, 0)
        c_lb = t * np.maximum(s - q, 0)
        x = pd.DataFrame({"bucket": m.bucket.values, "unc": m.kind_unc.values, "late": m.kind_late.values,
                          "cens": m.kind_cens.values, "U": m.U.values == 1, "q": q,
                          "c_unc": c_unc, "c_late": c_late, "c_lb": c_lb, "h_unc": s <= q, "h_late": rc <= q})
        for b, g in [("all", x)] + [(b, g) for b, g in x.groupby("bucket", observed=True)]:
            rows.append(dict(variant=v, tau=t, bucket=b,
                             unc_cost=g.c_unc[g.unc].mean(), late_cost=g.c_late[g.late].mean(), lb_cost=g.c_lb[g.cens].mean(),
                             unc_service=g.h_unc[g.unc].mean(), late_service=g.h_late[g.late].mean(),
                             mean_q=g.q.mean(), mean_q_U=g.q[g.U].mean() if g.U.any() else np.nan,
                             n_unc=int(g.unc.sum()), n_late=int(g.late.sum()), n_cens=int(g.cens.sum())))
        if t == 0.9:
            per_unc[v] = pd.Series(c_unc[m.kind_unc.values], index=m.series.values[m.kind_unc.values]).groupby(level=0).mean()
            per_late[v] = pd.Series(c_late[m.kind_late.values], index=m.series.values[m.kind_late.values]).groupby(level=0).mean()
S = pd.DataFrame(rows)
pu = pd.DataFrame(per_unc).add_prefix("unc_"); pl = pd.DataFrame(per_late).add_prefix("late_")
ps = pd.concat([pu, pl], axis=1); ps.index.name = "series"
ps["U_share"] = ushare.reindex(ps.index); ps["bucket"] = bucket.reindex(ps.index)
ps.to_csv(os.path.join(out_dir, "per_series_tau09.csv"))

pairs = [("ZS_imp28", "ZS_rec"), ("FT_imp28", "FT_rec"), ("FT_imp28", "ZS_imp28"), ("ZS_impem", "ZS_imp28"),
         ("FT_impem", "FT_imp28"), ("ZS_rec", "ZS_naive")]
tests = []
for kind, tab in [("unc", pu), ("late", pl)]:
    for scope in ["all", ">30%"]:
        for a, b in pairs:
            ca, cb = f"{kind}_{a}", f"{kind}_{b}"
            if ca not in tab or cb not in tab: continue
            x = tab[[ca, cb]].dropna()
            if scope != "all":
                x = x[bucket.reindex(x.index).values == scope]
            if len(x) < 5: continue
            diff = x[ca] - x[cb]
            pv = wilcoxon(x[ca], x[cb]).pvalue if (diff != 0).any() else 1.0
            tests.append(dict(kind=kind, scope=scope, pair=f"{a} vs {b}", n_series=len(x),
                              share_first_lower=round((x[ca] < x[cb]).mean(), 4), mean_diff=round(diff.mean(), 5), p=f"{pv:.3g}"))
TT = pd.DataFrame(tests)

wall = []
st = os.path.join(work, "status.txt")
if os.path.exists(st):
    L = open(st).read().splitlines()
    for i, l in enumerate(L):
        mm = re.match(r"([\d.]+) s$", l.strip())
        if mm and i > 0 and "start" in L[i - 1]:
            wall.append(dict(step=L[i - 1].split("start ", 1)[1], wall_s=float(mm.group(1))))
fits = [json.load(open(os.path.join(work, "ckpt", v, "fit_info.json"))) for v in V
        if os.path.exists(os.path.join(work, "ckpt", v, "fit_info.json"))]
md = lambda df: df.to_markdown(floatfmt=".4f", index=False) if len(df) else "(none)"
s9 = S[S.tau == 0.9]
out = ["# Chronos-2 on real FreshRetailNet (2,000 series), unrecoverable-day preprocessing\n",
       f"Test rows {len(T)} (dt >= 2025-04-15): unc {int(T.kind_unc.sum())}, late {int(T.kind_late.sum())}, censored {int(T.kind_cens.sum())}, U {int(T.U.sum())}. "
       f"Series per U-share bucket: {bucket.value_counts().sort_index().to_dict()}. Models found: {V}.\n",
       "Truth: unc = sales on uncensored days (low-demand bias); late = recovered on censored days with rec_ok and so_hour>=12 "
       "(high-demand bias); lb = Powell lower bound tau*max(sales-q,0) on all censored days.\n",
       "## Fit settings\n", md(pd.DataFrame(fits)), "\n## Wall time per step\n", md(pd.DataFrame(wall)),
       "\n## tau 0.9, all series\n", md(s9[s9.bucket == "all"].drop(columns=["tau", "bucket"])),
       "\n## tau 0.9 by U-share bucket\n", md(s9[s9.bucket != "all"].drop(columns=["tau"]).sort_values(["bucket", "variant"])),
       "\n## All taus, all series\n", md(S[S.bucket == "all"].drop(columns=["bucket"])),
       "\n## All taus by bucket\n", md(S[S.bucket != "all"].sort_values(["bucket", "variant", "tau"])),
       "\n## Paired Wilcoxon over series, tau 0.9 (per-series mean cost)\n", md(TT)]
open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
