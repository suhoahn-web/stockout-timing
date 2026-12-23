#!/usr/bin/env bash
# Sensitivity of the LightGBM results to the hyper-parameters (Online Supplement, Table A9).
# Run from the package root. Each line changes one setting; everything else is as in the main run.
# The first line repeats the main setting and reproduces the corresponding cells of Table 3 (calibrated panel, seed 0; only the imputation draws of U2 are renewed).
set -euo pipefail
export PANEL=calib METHODS=ORA,M1,U0,U2 TAUS=0.9
OUT=results/hp_sensitivity; mkdir -p "$OUT"
python code/maintable/main_table.py 0 "$OUT/base"                              # 63 leaves, 200 per leaf, rate 0.05, 400 rounds
HP_NL=31  HP_MD=100 python code/maintable/main_table.py 0 "$OUT/small"         # smaller trees
HP_NL=127 HP_MD=400 python code/maintable/main_table.py 0 "$OUT/large"         # larger trees
HP_LR=0.1  HP_NR=200 python code/maintable/main_table.py 0 "$OUT/fast"         # faster learning
HP_LR=0.03 HP_NR=800 python code/maintable/main_table.py 0 "$OUT/slow"         # slower learning
