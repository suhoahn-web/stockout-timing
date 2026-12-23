#!/bin/bash
# Chronos-2 on real FreshRetailNet panel; one process per model. Uses ${WORK:-$HOME/chronos_work}/chronos_ft2.py helpers.
cd ${WORK:-$HOME/chronos_work}/real7
export CHRONOS_MODEL=$HOME/chronos_work/models/chronos-2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/chronos_work
PY=${WORK:-$HOME/chronos_work}/venv/bin/python; W=${WORK:-$HOME/chronos_work}/real7/run; mkdir -p $W/logs
step() { echo "$(date +%T) start $*" >> $W/status.txt; /usr/bin/time -f "%e s" -a -o $W/status.txt $PY chronos_real.py real_panel.parquet $W "$@" > $W/logs/$2_$4.log 2>&1; echo "$(date +%T) exit $? $*" >> $W/status.txt; }
for v in ZS_naive ZS_rec ZS_imp28 ZS_impem; do step --stage pred --variants $v; done
for v in FT_rec FT_imp28; do step --stage fit --variants $v --steps 2000; done
for v in FT_rec FT_imp28; do step --stage pred --variants $v; done
$PY eval_real.py real_panel.parquet $W out_real7 > $W/logs/eval.log 2>&1
echo "$(date +%T) MAIN DONE" >> $W/status.txt
step --stage fit --variants FT_impem --steps 2000
step --stage pred --variants FT_impem
$PY eval_real.py real_panel.parquet $W out_real7 > $W/logs/eval.log 2>&1
echo "$(date +%T) ALL DONE" >> $W/status.txt
