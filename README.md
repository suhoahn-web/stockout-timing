# Replication package

**Paper:** When does stockout timing help? Building and evaluating forecasting histories under lost sales

- **Assembled:** 11 December 2026; updated 24 December 2026. Table, figure and section numbers follow the current manuscript (Tables 1–7, Figs. 1–3) and its Online Supplement (Part A: Sections A.1–A.9 and Tables A1–A9; Part B: Tables S1–S5 and Figs. S1–S2). A permanent archive with a DOI will be added after acceptance.
- **Contact:** open an issue in this repository, or write to the corresponding author named in the paper.
- **Licence of the code:** MIT (see `LICENSE`). The copyright line names "the authors"; the author name is added when the paper is published.

This repository contains the code that produces every table and figure in the paper; the scripts write their result files to `results/`.

## 1. Data

| Item | Source | Licence |
|---|---|---|
| FreshRetailNet-LT, `train.parquet` (22,939 store–item series, 5 Jun 2023 – 13 Jul 2025, hourly sales and hourly stock status) | Wang et al. (2025, arXiv:2505.16319), Hugging Face dataset [Dingdong-Inc/FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT) | CC BY 4.0 |

The raw data are not included. Download `train.parquet` and then build the analysis sample (2,000 series with at least 700 days, seed 0):

```
python code/frn/frn_prep.py <path>/train.parquet data/frn_sub.parquet
```

- Expected result: 1,510,660 series-days, 728 stores, 103 items, and 47.1% stockout days.
- The test period starts on 2025-04-15 (`SPLIT` in `code/frn/frn_pilot.py`) and contains 174,747 series-days.

## 2. Paths

All paths are relative to one root folder, the folder that holds this README. Run every command from that folder.

- Each Python script sets `_ROOT` to the package root (three folders above the script). Set the environment variable `REPRO_ROOT` to use another root.
- `data/frn_sub.parquet` is the analysis sample (step 1 below).
- `work/` holds intermediate files of the Fig. 3 analysis; `results/` and `figures/` receive the outputs. Create them before running: `mkdir -p work results/review results/maintable/v2 results/maintable/tkflog results/weak results/stats results/rerun results/tobit figures`.
- The GPU shell scripts use `$WORK` (default `$HOME/chronos_work`) as their working folder and `$CONDA_ROOT` (default `$HOME/miniconda3`) for the TimesFM and Moirai environments. `gpu/real7/fm_zs.py` reads the TimesFM-2.5 and Moirai-2 checkpoints from `$TSFM_CKPT` (default `checkpoints/`).
- Copy `gpu/chronos_ft2.py` into the GPU working folder next to the scripts of `gpu/real7/` and `gpu/tau/`.

Only the paths were changed when the package was prepared, with these later exceptions. The annotation in Fig. 1(b) was split over three lines so that it stays inside the panel, and the annotation in Fig. S1(b) was moved to the upper left corner so that it does not cover a data point. `code/review/panel_stats.py` was added, which recomputes the statistics of Table 2 in one run. `code/review/hybrid_rule.py` and `u_sales_ratio_panels.py` now hand the package root to the process they start (without it they stopped with a NameError). The LightGBM hyper-parameters can be overridden with the `HP_*` variables (the defaults are the values used in the paper). The verdict labels written by the two scripts `code/stats/wilcoxon_tables.py` and `wilcoxon_rerun.py` were translated into English. None of these changes affects a number in the paper. The figures in the paper and its Online Supplement are the output of the two scripts in `code/figures/`.

## 3. Environment

**CPU experiments** (LightGBM, Tobit Kalman filter, statistics). The reruns of 11 December 2026 used:

| Package | Version used for the 2026-12-11 reruns |
|---|---|
| Python | 3.13.18 |
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| scipy | 1.18.1 |
| lightgbm | 4.7.0 |
| statsmodels | 0.15.0 |
| pyarrow | 26.0.1 |
| numba | 0.68.1 |
| matplotlib | 3.11.2 |

- Versions used for the first runs of each experiment: not recorded (see open item 1 in Section 8).
- With these versions, 15 of 16 LightGBM runs reproduced the earlier result files exactly (`code/stats/wilcoxon_rerun.py` writes the comparison to `results/stats/rerun_check.csv`).
- `requirements-cpu.txt` pins the versions above.

**GPU experiments** (time series foundation models), run on one NVIDIA A100 80 GB PCIe (driver 595.112.07, Linux 5.15). Full `pip freeze` lists are in `gpu/env/`.

| Model | Environment on the GPU server | Key packages |
|---|---|---|
| Chronos-2 (zero-shot and LoRA fine-tuning) | venv `~/chronos_work/venv`, Python 3.11.15 | `chronos-forecasting` 3.0.0, `torch` 2.10.0, `peft` 0.20.0, `transformers` 5.14.1, `numpy` 2.4.6, `pandas` 3.0.5 (`gpu/env/env_chronos_venv.txt`) |
| TimesFM-2.5 (zero-shot) | conda `tsfm`, Python 3.11.15 | `timesfm` 2.0.2 (editable install of the official repository), `torch` 2.10.0 (`gpu/env/env_tsfm.txt`) |
| Moirai-2 (zero-shot) | conda `moirai`, Python 3.11.15 | `uni2ts` 2.0.0, `torch` 2.4.1, `gluonts` 0.14.4, `pytorch-lightning` 2.6.5 (`gpu/env/env_moirai.txt`) |

- The conda `tsfm` environment also contains `chronos-forecasting` 2.3.1, but no Chronos-2 result in the paper was produced there: `gpu/real7/run_follow.sh` runs Chronos-2 with the venv and only TimesFM and Moirai with the conda environments.
- The model weights are loaded from local copies (`CHRONOS_MODEL=<dir>`, `HF_HUB_OFFLINE=1`; TimesFM and Moirai from a local checkpoint folder set in `gpu/real7/fm_zs.py`).
- The first zero-shot pilot (`gpu/early/`, not in the paper's tables) ran on a laptop with an Intel Arc GPU: Python 3.13.2, `torch` 2.15.0+xpu, `chronos-forecasting` 3.0.0, `peft` 0.22.0 (`gpu/env/env_pc_chronos2.txt`).
- `gpu/chronos_ft2.py` is the helper module that `gpu/real7/chronos_follow.py` and the other fine-tuning scripts import (data preparation, LoRA fitting, prediction). Copy it next to those scripts before running them.
- LightGBM is not installed in any GPU-server environment; all LightGBM runs used the CPU environment above.

## 4. Run order

| Step | Command | Output | Approx. time |
|---|---|---|---|
| 1 | `python code/frn/frn_prep.py train.parquet data/frn_sub.parquet` | analysis sample | minutes |
| 2 | `PANEL=calib python code/maintable/main_table.py 0 results/maintable/calib_s0` (also seed 1; `PANEL=nb` seed 0 → `nb_s0`) | Table 3, Supplement Table A2, Fig. 2 (LightGBM): `*.csv`, `*.rows.parquet`, `*.q.parquet` | hours on 4 cores |
| 3 | `PANEL=calib METHODS=TKFlog,TKFlogI,TKFlogR,TKFlogB,TKFlogO python code/maintable/main_table.py 0 results/maintable/tkflog/calib_s0` (output file names as in `results/maintable/tkflog/`) | TKFlog rows of Table 3, Supplement Table A3 | hours |
| 4 | `python code/maintable/make_main_table.py calib_s0 calib_s1 nb_s0` | `main_table.md`, `main_table_pairs.csv` | minutes |
| 5 | `python code/maintable/tkflog_tests.py` | `tkflog/tests_*.csv` | minutes |
| 6 | `python code/maintable/real_table.py results/maintable/real`, then `real_pairs.py` | Table 6 Panel A | hours |
| 7 | `python code/maintable/proxy_check.py` | Supplement Table A4 | under an hour |
| 8 | `code/weak/`: `real_bins_run.py`, `calib_bins_run.py 0`, `bins_analysis.py`, `calib_proxy_bins.py`, `overforecast_decomp.py` | Fig. 3, Table 6 Panel C | hours |
| 9 | `python code/review/cl/closed_loop_recon.py <seed> <out>` (seeds 0 and 1; `TAU=0.9 NSER=500 RETRAIN=28`), then `python code/review/cl/closed_loop_tkf.py <seed> <out>` and `cl_compare.py` | Table 4, Fig. S1 | hours |
| 10 | `WIN=em_28 python code/frn/lgbm_unrec2.py <seed> <out>` (`STOCK_MIN=0.5 STOCK_ABS=0.5` for the calibrated panel; `DIST=pln` for the Poisson–lognormal panel) and `DIST=pln python code/frn/lgbm_unrec.py 0 <out>` | EM rows of Supplement Table A7; Poisson–lognormal results of Supplement Section A.8 | hours |
| 11 | `python code/stats/wilcoxon_tables.py`, `wilcoxon_rerun.py`, `make_tables.py` | statistical tests | minutes |
| 12a | Online Supplement, Part B (summary in Supplement Table A6): `bash code/review/queue1.sh`, `queue2.sh`, `queue3.sh` (timing-agnostic baselines ALLREC/ALLIMP/MIG, ρ₀ sensitivity, robustness panels, validation-period refits), then `python code/maintable/make_main_table_v2.py` and, in `code/review/`, `proxy_kendall.py`, `scaled_costs.py`, `tradeoff.py`, `hybrid_rule.py`, `hybrid_scale_posthoc.py`, `variant_rules.py`, `compare_runs.py`, `panel_stats.py`, `u_sales_ratio_panels.py`, `restock_stats.py` (needs the hourly stock file from `extract_stock_hours.py`) | Table 2, Table 3 rows MIG/ALLIMP/ALLREC, Table 6 Panel B, Table 7, Supplement Table A6 and Tables S1–S5 | hours |
| 12 | GPU: `gpu/real7/gen_calib_semisyn.py train.parquet <seed> calib_s<seed>.parquet`, `build_real_panel.py`, then `run_real7.sh`, `run_follow.sh` (blocks A–E), `run_unc_U1.sh`, `run_unc_U2.sh`, `gpu/tau/run_tau.sh` | Table 5, Fig. 2 (Chronos-2), Supplement Table A7 Panel A | 25–50 min per zero-shot pass; 35–50 min per fine-tuning run |
| 13 | `bash code/review/hp_sensitivity/run.sh` (the main setting and four variations of the LightGBM hyper-parameters; ORA, M1, U0, U2 at τ = 0.9, calibrated panel, seed 0) | Supplement Table A9: `results/hp_sensitivity/*.csv` | 5–7 min per setting on 4 cores |

LightGBM uses `num_threads=4`. Running two LightGBM jobs in parallel on a 4-core machine doubles the run time.

## 5. Map from tables and figures to scripts

| Output in the paper | Script(s) | Result file(s) written by the scripts |
|---|---|---|
| Data statistics of Section 4.1 and Table 2 | `code/frn/frn_prep.py`, `code/frn/frn_eda*.py`; `code/review/panel_stats.py`, `u_sales_ratio_panels.py` | `results/review/panel_stats_table2.csv`, screen output |
| Table 3 (Panels A, B), Supplement Table A2 | `code/maintable/main_table.py`, `make_main_table.py`; rows MIG/ALLIMP/ALLREC: `code/review/exp_run.py`, `code/maintable/make_main_table_v2.py` | `results/maintable/main_table.md`, `main_table_pairs.csv`, `results/maintable/v2/` |
| TKFlog in Table 3, Supplement Table A3 | `code/tobit/tkf.py`, `tkf_panel.py`, `code/maintable/main_table.py`, `tkflog_tests.py` | `results/maintable/tkflog/` |
| TKF validation against Table 5 of Trapero et al. (2024) (Section 3.4) | `code/tobit/replicate_trapero.py`, `compare_paper.py` | `results/tobit/` |
| Table 5 | `gpu/real7/chronos_follow.py`, `eval_follow.py`, `fm_zs.py`, `run_follow.sh` (blocks A and C) | `results/chronos_per_series/out_followup_lab06__out_A_s*.csv`, `__out_C_s0.csv`, `tau_summary_calib_s0.csv` |
| Fig. 2 | `code/maintable/main_table.py` (LightGBM); `gpu/tau/run_tau.py`, `eval_tau.py`, `wilcoxon_tau.py` (Chronos-2) | `main_table_pairs.csv`, `tau_summary_calib_s0.csv`, `wilcoxon_tau_calib_s0.csv` |
| Table 4, Fig. S1 (closed loop; Section 5.3) | `code/review/cl/closed_loop_recon.py` (ORA, M1, U0, U2), `closed_loop_tkf.py` (TKF, TKFlog), `cl_compare.py` | `results/cl_s0.csv`, `cl_s1.csv`, `results/review/cl_tkf_s*.csv`, `cl_all_summary.csv`, `cl_all_diffs.csv` |
| Table 6 Panel A | `code/maintable/real_table.py`, `real_pairs.py` | `results/maintable/real.csv`, `real_pairs.csv`, `tkflog/real.csv` |
| Table 6 Panel C (service levels; Section 5.5) | `code/weak/overforecast_decomp.py` | `results/weak/decomp_*.csv`, `daytype_*.csv` |
| Supplement Table A4; Table 6 Panel B (rank correlations) | `code/maintable/proxy_check.py` (Table A4), `code/review/proxy_kendall.py` (Table 6 Panel B) | `results/maintable/proxy_check_calib_s0.csv`, `results/review/proxy_kendall.csv` |
| Online Supplement Tables S1, S2, Fig. S2 | `code/review/tradeoff.py`, `scaled_costs.py` | `results/review/tradeoff_*.csv`, `scaled_costs.csv`, `size_quartiles_U2_vs_TKFlog.csv` |
| Online Supplement Table S3 (boundary ρ₀) | `code/review/exp_run.py` (`METHODS=U2r0.05,...`), `compare_runs.py` | `results/review/rho0_calib_s0.*`, `tab_rho0_calib_s0.csv` |
| Table 7, Online Supplement Table S4 | `code/review/exp_run.py` (`VARIANT=restock,r1,r10,shift`), `variant_rules.py`, `compare_runs.py` | `results/review/var_*`, `varcmp_*` |
| Online Supplement Table S5 | `code/review/main_table_val.py`, `hybrid_rule.py`, `hybrid_scale_posthoc.py` (post hoc) | `results/review/val_*`, `hybrid_rule.csv`, `hybrid_kgrid.csv`, `hybrid_scale_posthoc.csv` |
| Restocking statistics (Section 4.1) | `code/review/extract_stock_hours.py`, `restock_stats.py` | `results/review/restock_*.csv` |
| Fig. 3 | `code/weak/calib_bins_run.py`, `real_bins_run.py`, `bins_analysis.py`, `calib_proxy_bins.py` | `results/weak/bins_*.csv`, `dose_response_spearman.csv` |
| Supplement Table A7, Panel A | `gpu/real7/run_follow.sh` (B, B2), `run_unc_U1.sh`, `run_unc_U2.sh` | `results/chronos_per_series/out_uncert_lab06__*.csv`, `out_followup_lab06__out_B2_s0.csv` |
| Supplement Table A7, Panel B; Section A.8 (Poisson–lognormal panel) | `code/frn/lgbm_unrec2.py`, `lgbm_recunc.py`, `lgbm_unrec.py`; `code/stats/wilcoxon_rerun.py` | `results/rerun/`, `results/unrec_pln_s0.csv`, `results/unrec_em28_pln.csv`, `results/stats/pairwise_tests_rerun.csv` |
| Supplement Table A9 (LightGBM hyper-parameter sensitivity; Section 3.3) | `code/review/hp_sensitivity/run.sh`, which sets `HP_NL`, `HP_MD`, `HP_LR`, `HP_NR` for `code/maintable/main_table.py` and `code/frn/frn_pilot.py` (defaults = the values used in the paper) | `results/hp_sensitivity/*.csv` |
| Real-data Chronos-2 results (Section 5.5) | `gpu/real7/build_real_panel.py`, `chronos_real.py`, `eval_real.py`, `run_real7.sh` | `results/chronos_per_series/out_real7_lab06__out_real7.csv` |
| Figs. 1–3, S1, S2 (drawing) | `code/figures/make_figures.py <out_dir>` (paper Fig. 3 is the file `fig4_by_opening_share`; `fig3_closed_loop` is the earlier closed-loop figure, replaced by Fig. S1) and `code/figures/make_figures_appendix.py <out_dir>` | `fig1`–`fig4`, `figA1_closed_loop_tkf`, `figA2_tradeoff` (`.pdf`, `.png`) |

## 6. Implementation details that the paper text summarises

- **U2 in LightGBM:**
  - The input history uses the mean of 20 draws from the truncated distribution (10 in the closed loop).
  - The training targets use 5 draws with weight 0.2 each.
  - The draws come from a negative binomial (size 3) on the semi-synthetic panels and a gamma (shape 3) on the real data.
- **U2 in Chronos-2:**
  - The input history uses the closed-form conditional mean.
  - In fine-tuning, the opening-stockout targets are redrawn for every sampled window (rng 321).
- **U0:** in the LightGBM input history, opening-stockout days enter at their sales, and these days are dropped from the targets. In the Chronos-2 fine-tuning targets they are missing.
- **TKF:**
  - The "mixed" update reduces to the ordinary Kalman filter when nothing is censored.
  - The variances are estimated by Nelder–Mead.
  - The official SSpace (MATLAB) Tobit code is distributed encrypted, so the filter was re-implemented from the equations in Trapero et al. (2024).
  - The re-implementation reproduces their Table 5 within ±1% for the i.i.d. and IMA(1,1) settings.
- **Costs and tests:**
  - All costs are pooled means over series-days.
  - Statistical tests pair series-level mean costs (Wilcoxon signed-rank test, Holm adjustment) and use a series bootstrap with 2,000 replications.
  - The closed loop uses a moving-block bootstrap (block 7, 5,000 replications).

## 7. Folder structure

```
./
  README.md               this file
  LICENSE                 MIT licence
  requirements-cpu.txt
  code/frn/               data preparation, semi-synthetic panels, LightGBM treatments, closed loop, EM
  code/maintable/         main-table runs, real-data table, proxy check, TKFlog tests, Fig. 3 groups
  code/tobit/             Tobit Kalman filter, panel wrapper, replication of Trapero et al. (2024)
  code/weak/              opening-stockout groups, service-level decomposition
  code/stats/             Wilcoxon tests and summary tables
  code/review/            analyses of Section 5.6 and of the Online Supplement, Part B (summarised in Supplement Table A6): timing-agnostic baselines, proxies, trade-off, robustness panels, selection rules
  code/review/cl/         closed loop with TKF/TKFlog and the restored semi-synthetic builder (see the note below)
  code/review/hp_sensitivity/  LightGBM hyper-parameter sensitivity (Supplement Table A9)
  gpu/real7/              Chronos-2, TimesFM-2.5 and Moirai-2 scripts and run files (GPU server)
  gpu/tau/                Chronos-2 runs at seven service levels (Fig. 2)
  gpu/early/              first zero-shot scripts (pilot, not used in the paper's tables)
  code/figures/           scripts that draw Figs. 1–3 and S1–S2
  gpu/chronos_ft2.py      shared Chronos-2 fine-tuning helper
  gpu/env/                package lists (pip freeze) of the GPU environments and the server's GPU and OS
  gpu/*.json, *.md        fine-tuning settings recorded by the library, API notes
```

Note on the closed loop: the saved `code/frn/frn_semisyn_nb.py` does not export the intraday-shape columns that the closed loop needs, so `code/frn/closed_loop.py` does not run as saved. `code/review/cl/frn_semisyn_nb.py` restores that export without changing the random-number order, and `closed_loop_recon.py` uses it; `closed_loop_recon_check.py` reproduced the saved results to the fifth decimal.

## 8. Notes and open items

1. Record the package versions of the first CPU runs, if they can still be found (the CPU versions above are those of the 2026-12-11 reruns, which reproduced 15 of 16 result files exactly).
2. After acceptance, deposit the package in a permanent archive with a DOI and add the author name to `LICENSE`.
3. (Done 2026-12-12.) `code/maintable/fig4_groups.py` now groups series by the training-period share of opening stockouts, as the paper does (1,186 / 676 / 90 / 48 series; 44 with late stockouts above 30%), and writes `results/maintable/fig3_groups_train.csv`. It pools costs over series-days, whereas the numbers in the paper (Fig. 3, Sections 5.2 and 5.5) come from `code/weak/`, which averages series means; the pooled version gives a larger unc saving in the group above 30% (−24.3% against −13.1%) and the same late saving (−13.8%). The earlier all-day version is `results/maintable/fig4_groups.csv`.
