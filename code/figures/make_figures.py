"""Figures 1-4 of the paper from the project result files (no model is refit).
Usage: python make_figures.py <out_dir>   (reads <root>/results and data/frn/frn_sub.parquet)
Fig. 1 uses one real FreshRetailNet-LT series as an illustration; the other figures plot numbers reported in the tables of the paper and its Online Supplement.
File fig4_by_opening_share is Fig. 3 of the paper; fig3_closed_loop is superseded by Fig. S1 (make_figures_appendix.py)."""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # package root
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gamma
sys.path.insert(0, _ROOT + "/code/frn")
import frn_pilot as fp

OUT = sys.argv[1] if len(sys.argv) > 1 else _ROOT + "/figures"
_os.makedirs(OUT, exist_ok=True)
R = _ROOT + "/results/"
# palette: reference categorical slots 1-3 (validated all-pairs), neutral gray for references
C1, C2, C3, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 300})

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.close(fig)

# ---------------- Fig. 1: two types of stockout day (one real series) ----------------
def fig1():
    s = pd.read_parquet(_ROOT + "/data/frn_sub.parquet")
    s["dt"] = pd.to_datetime(s.dt)
    d = fp.recover(s).sort_values(["series", "dt"]).reset_index(drop=True)
    hc = [f"h{h}" for h in range(16)]
    U = (d.censored == 1) & (d.rec_ok == 0)
    late = (d.censored == 1) & (d.rec_ok == 1) & (d.so_hour.between(10, 13))
    # level for imputation: trailing 28-day mean of non-opening-stockout days (recovered / sales)
    base = d.recovered.where(~U)
    d["lvl"] = base.groupby(d.series).transform(lambda x: x.shift(1).rolling(28, min_periods=7).mean())
    cand = d[U & (d.sales > 0) & (d.sales < 0.5 * d.lvl) & (d.dt >= fp.SPLIT)]
    for sid in cand.series.unique():
        g = d[d.series == sid]
        l = g[late.loc[g.index] & (g.dt >= fp.SPLIT) & (g.recovered > 1.6 * g.sales)]
        if len(l) and g.loc[cand[cand.series == sid].index[0], "lvl"] > 2:
            break
    u = d.loc[cand[cand.series == sid].index[0]]; lt = d.loc[l.index[0]]
    prof = d[(d.series == sid) & (d.dt < fp.SPLIT) & (d.censored == 0)][hc].sum(); prof = prof / prof.sum()
    hours = np.arange(6, 22)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for a, row, ttl in [(ax[0], lt, "(a) Late stockout"), (ax[1], u, "(b) Opening stockout")]:
        h0 = int(row.so_hour)
        a.axvspan(6 + h0 - 0.5, 21.5, color="#f2f2f2", lw=0)
        a.text(6 + h0 - 0.3, 0.02, "out of stock", transform=a.get_xaxis_transform(), color=INK2, fontsize=8, va="bottom")
        a.bar(hours, row[hc].astype(float).values, width=0.8, color=C1, label="observed hourly sales")
        a.set_title(ttl, loc="left", fontsize=9, color=INK); a.set_xlabel("hour of day"); a.set_xlim(5.4, 21.6); a.set_xticks([6, 9, 12, 15, 18, 21])
    lvl = float(lt.recovered)
    ax[0].plot(hours, prof.values * lvl, color=C2, marker="o", ms=3, lw=1.5, label="intraday profile × recovered demand")
    ax[0].set_ylabel("units")
    ax[0].text(0.02, 0.97, f"sales {lt.sales:.1f}, observed share ρ = {lt.sales/lvl:.2f}\nrecovered demand {lvl:.1f}",
               transform=ax[0].transAxes, fontsize=8, color=INK, va="top")
    m, y, k = float(u.lvl), float(u.sales), 3.0
    sc = m / k; pr = gamma.sf(y, k, scale=sc); Ey = (m * gamma.sf(y, k + 1, scale=sc)) / pr
    ax[1].text(0.25, 0.97, f"sales {y:.1f} (lower bound), 28-day level {m:.1f}\nimputed E[D | D > sales] = {Ey:.1f}",
               transform=ax[1].transAxes, fontsize=8, color=INK, va="top")
    top = max(ax[0].get_ylim()[1], ax[1].get_ylim()[1]) * 1.45
    for a in ax: a.set_ylim(0, top)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "fig1_stockout_types")
    return dict(series=int(sid), late_day=str(pd.Timestamp(lt["dt"]).date()), open_day=str(pd.Timestamp(u["dt"]).date()))

# ---------------- Fig. 2: saving of U2 over U0 by service level ----------------
def fig2():
    p = pd.read_csv(R + "maintable/main_table_pairs.csv")
    lg = p[(p.run == "calib_s0") & (p.A == "U0") & (p.B == "U2")].sort_values("tau")
    w = pd.read_csv(R + "chronos_per_series/wilcoxon_tau_calib_s0.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    series = [("LightGBM", lg.tau.values, -100 * lg.rel_change.values, lg.share_B_better.values, C1)]
    for nm, lab, col in [("ZS", "Chronos-2 zero-shot", C2), ("FT", "Chronos-2 fine-tuned", C3)]:
        x = w[w.pair == nm].sort_values("tau")
        series.append((lab, x.tau.values, -x.pooled_change_pct.values, x.share_imp28_cheaper.values, col))
    pos = np.arange(7)
    for lab, t, v, sh, col in series:
        ax.plot(pos, v, color=col, lw=2)
        for xi, vi, si in zip(pos, v, sh):
            ax.plot(xi, vi, "o", ms=6, color=col, mfc=col if si >= 0.5 else "white", mew=1.6, zorder=3)
        ax.text(pos[-1] + 0.12, v[-1], lab, color=INK, fontsize=8, va="center")
    ax.set_xticks(pos, ["0.5", "0.6", "0.7", "0.8", "0.9", "0.95", "0.99"]); ax.set_xlim(-0.3, 8.6)
    ax.set_xlabel("target service level τ"); ax.set_ylabel("cost saving of U2 over U0 (%)")
    ax.axhline(0, color=INK2, lw=0.8)
    fig.tight_layout(); save(fig, "fig2_saving_by_tau")

# ---------------- Fig. 3: closed loop by 28-day period ----------------
def fig3():
    cl = pd.concat([pd.read_csv(R + f"cl_s{s}.csv") for s in (0, 1)])
    cl = cl[cl.day < 84].copy(); cl["period"] = cl.day // 28
    g = cl.groupby(["seed", "method", "period"])[["cost", "unrec"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    cols = {"ORA": GRAY, "M1": C2, "U0": C3, "U2": C1}
    labs = ["days 1–28", "29–56", "57–84"]
    for k, (met, yl) in enumerate([("cost", "mean pinball cost"), ("unrec", "opening-stockout share (%)")]):
        a = ax[k]
        for m in ["ORA", "M1", "U0", "U2"]:
            for sd, ls in [(0, "-"), (1, "--")]:
                x = g[(g.method == m) & (g.seed == sd)].sort_values("period")
                yv = x[met].values * (100 if met == "unrec" else 1)
                a.plot(x.period, yv, ls, color=cols[m], marker="o", ms=4, lw=1.8 if sd == 0 else 1.2)
            a.text(2.1, yv[-1] if m != "ORA" or met == "cost" else yv[-1], m, color=INK, fontsize=8, va="center")
        a.set_xticks([0, 1, 2], labs); a.set_xlim(-0.2, 2.5); a.set_ylabel(yl)
        a.set_title(["(a) Realised cost", "(b) Self-generated opening stockouts"][k], loc="left", fontsize=9)
    ax[1].text(0.02, 0.97, "solid: seed 0, dashed: seed 1", transform=ax[1].transAxes, fontsize=7.5, color=INK2, va="top")
    fig.tight_layout(); save(fig, "fig3_closed_loop")
    return g

# ---------------- Fig. 4: saving by opening-stockout share ----------------
def fig4():
    c = pd.read_csv(R + "weak/bins_calib_lgbm.csv"); r = pd.read_csv(R + "weak/bins_real_lgbm.csv")
    c = c[(c.tau == 0.9) & (c.metric.astype(str).str.lower() == "true") & (c.A == "U0") & (c.B == "U2")]
    r = r[(r.tau == 0.9) & (r.A == "U0") & (r.B == "U2_28")]
    bins = ["<5%", "5-15%", "15-30%", ">30%"]
    # hatching keeps the three bars distinguishable in greyscale print (colours unchanged)
    sets = [("calibrated panel, true cost", c, C1, None), ("real data, unc proxy", r[r.metric == "unc"], C2, "////"),
            ("real data, late proxy", r[r.metric == "late"], C3, "xxxx")]
    fig, ax = plt.subplots(figsize=(5.6, 3.0)); wdt = 0.26
    for j, (lab, x, col, hat) in enumerate(sets):
        x = x.set_index("bin").loc[bins]
        pos = np.arange(4) + (j - 1) * wdt
        v = 100 * x.rel_change.values; lo = 100 * x.ci_lo.values; hi = 100 * x.ci_hi.values
        ax.bar(pos, v, width=wdt - 0.03, color=col, label=lab, hatch=hat, edgecolor="white", linewidth=0)
        ax.errorbar(pos, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK2, lw=0.9, capsize=2)
    ax.axhline(0, color=INK2, lw=0.8)
    nc = c.set_index("bin").loc[bins].n_series.values; nr = r[r.metric == "unc"].set_index("bin").loc[bins].n_series.values
    ax.set_xticks(np.arange(4), [f"{b}\n({a} / {q})" for b, a, q in zip(["<5%", "5–15%", "15–30%", ">30%"], nc, nr)])
    ax.set_xlabel("share of opening-stockout days in the training period\n(series: calibrated panel / real data)")
    ax.set_ylabel("cost change of U2 vs U0 at τ = 0.9 (%)")
    ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout(); save(fig, "fig4_by_opening_share")
    return pd.concat([x.assign(set=l) for l, x, _, _ in sets])[["set", "bin", "n_series", "rel_change", "ci_lo", "ci_hi"]]

if __name__ == "__main__":
    print(fig1()); fig2(); print(fig3().round(3).to_string()); print(fig4().round(4).to_string())
