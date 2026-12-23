#!/bin/bash
R=${REPRO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}; cd "$R"; export FRN_SUB=$R/data/frn_sub.parquet; O=$R/results/review; C=$R/code/review; mkdir -p "$O"
PANEL=calib VARIANT=none METHODS=U2 TAUS=0.9 python3 $C/exp_run.py 0 $O/check_u2_calib_s0 > $O/check_u2_calib_s0.log 2>&1
PANEL=calib METHODS=TKFlog,U2 python3 $C/main_table_val.py 1 $O/val_calib_s1 > $O/val_calib_s1.log 2>&1
PANEL=nb METHODS=TKFlog,U2 python3 $C/main_table_val.py 0 $O/val_nb_s0 > $O/val_nb_s0.log 2>&1
PANEL=calib VARIANT=none METHODS=ALLREC,ALLIMP,MIG python3 $C/exp_run.py 0 $O/agn_calib_s0 > $O/agn_calib_s0.log 2>&1
echo QUEUE1 DONE
