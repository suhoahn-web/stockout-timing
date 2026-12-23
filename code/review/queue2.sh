#!/bin/bash
R=${REPRO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}; cd "$R"; export FRN_SUB=$R/data/frn_sub.parquet; O=$R/results/review; C=$R/code/review; mkdir -p "$O"
STOCK_MIN=0.5 STOCK_ABS=0.5 NDAYS=2 METHODS=M1,U2 python3 $C/cl/closed_loop_recon_check.py 0 $O/cl_recon_check_s0 > $O/cl_recon_check_s0.log 2>&1
STOCK_MIN=0.5 STOCK_ABS=0.5 METHODS=TKF,TKFlog python3 $C/cl/closed_loop_tkf.py 0 $O/cl_tkf_s0 > $O/cl_tkf_s0.log 2>&1
STOCK_MIN=0.5 STOCK_ABS=0.5 METHODS=TKF,TKFlog python3 $C/cl/closed_loop_tkf.py 1 $O/cl_tkf_s1 > $O/cl_tkf_s1.log 2>&1
PANEL=calib VARIANT=none METHODS=U2r0.05,U2r0.1,U2r0.2,U2r0.3 TAUS=0.5,0.9,0.99 python3 $C/exp_run.py 0 $O/rho0_calib_s0 > $O/rho0_calib_s0.log 2>&1
PANEL=nb VARIANT=none METHODS=ALLREC,ALLIMP,MIG python3 $C/exp_run.py 0 $O/agn_nb_s0 > $O/agn_nb_s0.log 2>&1
echo QUEUE2 DONE
