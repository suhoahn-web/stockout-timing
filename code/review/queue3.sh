#!/bin/bash
R=${REPRO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}; cd "$R"; export FRN_SUB=$R/data/frn_sub.parquet; O=$R/results/review; C=$R/code/review; mkdir -p "$O"
export TAUS=0.5,0.7,0.9,0.95,0.99
PANEL=calib VARIANT=restock METHODS=TKF,TKFlog,ORA,U0,U2,U2ra python3 $C/exp_run.py 0 $O/var_restock_s0 > $O/var_restock_s0.log 2>&1
PANEL=calib VARIANT=r1 METHODS=TKF,TKFlog,ORA,U0,U2 python3 $C/exp_run.py 0 $O/var_r1_s0 > $O/var_r1_s0.log 2>&1
PANEL=calib VARIANT=r10 METHODS=TKF,TKFlog,ORA,U0,U2 python3 $C/exp_run.py 0 $O/var_r10_s0 > $O/var_r10_s0.log 2>&1
PANEL=calib VARIANT=shift METHODS=TKF,TKFlog,ORA,U0,U2 python3 $C/exp_run.py 0 $O/var_shift_s0 > $O/var_shift_s0.log 2>&1
echo QUEUE3 DONE
