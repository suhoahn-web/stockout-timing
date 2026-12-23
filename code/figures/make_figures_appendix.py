"""Figures of the Online Supplement: Fig. S1 (closed loop incl. TKF, TKFlog; file figA1_closed_loop_tkf) and Fig. S2 (stock-service trade-off; file figA2_tradeoff).
Usage: python make_figures_appendix.py <out_dir>   (reads results/ and results/review/)"""
import os as _os
_ROOT = _os.environ.get("REPRO_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import os, sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else _ROOT + "/figures"; os.makedirs(OUT, exist_ok=True)
R = _ROOT + "/results/"
C1, C2, C3, C4, C5, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8e44ad", "#7a1f1f", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 300})
COLS = {"ORA": GRAY, "M1": C2, "U0": C3, "U2": C1, "TKF": C4, "TKFlog": C5}
MARK = {"ORA": "o", "M1": "v", "U0": "s", "U2": "o", "TKF": "D", "TKFlog": "^"}
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")

def figA1():
    a = pd.concat([pd.read_csv(R + f"cl_s{s}.csv") for s in (0, 1)])
    b = pd.concat([pd.read_csv(R + f"review/cl_tkf_s{s}.csv") for s in (0, 1)])
    cl = pd.concat([a[["seed", "method", "day", "cost", "unrec"]], b[["seed", "method", "day", "cost", "unrec"]]])
    cl = cl[cl.day < 84].copy(); cl["period"] = cl.day // 28
    g = cl.groupby(["seed", "method", "period"])[["cost", "unrec"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    labs = ["days 1–28", "29–56", "57–84"]
    order = ["ORA", "TKFlog", "TKF", "U2", "U0", "M1"]
    for k, (met, yl) in enumerate([("cost", "mean pinball cost"), ("unrec", "opening-stockout share (%)")]):
        ax_ = ax[k]
        for m in order:
            for sd, ls in [(0, "-"), (1, "--")]:
                x = g[(g.method == m) & (g.seed == sd)].sort_values("period")
                if x.empty: continue
                yv = x[met].values * (100 if met == "unrec" else 1)
                ax_.plot(x.period, yv, ls, color=COLS[m], marker=MARK[m], ms=4, lw=1.8 if sd == 0 else 1.1,
                         label=m if sd == 0 else None)
        ax_.set_xticks([0, 1, 2], labs); ax_.set_xlim(-0.2, 2.2); ax_.set_ylabel(yl)
        ax_.set_title(["(a) Realised cost", "(b) Self-generated opening stockouts"][k], loc="left", fontsize=9)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    ax[1].text(0.98, 0.97, "solid: seed 0, dashed: seed 1", transform=ax[1].transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "figA1_closed_loop_tkf")
    return g

def figA2():
    d = pd.read_csv(R + "review/tradeoff_points.csv"); d = d[d.panel == "calib_s0"]
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for m in ["ORA", "TKFlog", "TKF", "U2", "U0", "M1"]:
        x = d[d.method == m].sort_values("tau")
        ax.plot(x.mean_q, x.csl, "-", color=COLS[m], marker=MARK[m], ms=4, lw=1.6, label=m)
    ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("mean order quantity (units per series-day)"); ax.set_ylabel("achieved service level")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout(); save(fig, "figA2_tradeoff")

if __name__ == "__main__":
    print(figA1().round(3).to_string()); figA2()
