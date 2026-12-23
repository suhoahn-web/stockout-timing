#!/bin/bash
# Uncertainty follow-up (U2); max 2 queues at once
cd ${WORK:-$HOME/chronos_work}/follow
export CHRONOS_MODEL=$HOME/chronos_work/models/chronos-2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/chronos_work
PY=${WORK:-$HOME/chronos_work}/venv/bin/python; ST=$PWD/status_U2.txt; mkdir -p logs
S0=$PWD/calib_s0.parquet; S1=$PWD/calib_s1.parquet; REAL=${WORK:-$HOME/chronos_work}/real7/real_panel.parquet; R7=${WORK:-$HOME/chronos_work}/real7/run/pred
run() { local tag=$1; shift; echo "$(date +%T) start $tag" >> $ST; /usr/bin/time -f "%e s" -a -o $ST "$@" > logs/$tag.log 2>&1; echo "$(date +%T) exit $? $tag" >> $ST; }
cf() { local panel=$1 work=$2 stage=$3 name=$4; shift 4; run ${work}_${stage}_$name $PY chronos_follow.py $panel $work --stage $stage --name $name "$@"; }
ev() { run eval_$1 $PY eval_follow.py "${@:2}"; }
waitfor() { while [ ! -f "$1" ]; do sleep 60; done; }
# ---- U2: REAL panel, random 500 series (seed 0) + all >30% U-share series; 10 histories
CKI=$HOME/chronos_work/real7/run/ckpt/FT_imp28; W=U_real; O="--series_n 500 --add_highU"
cf $REAL $W pred ZS_imp28_sub --hist y_imp28 $O; cf $REAL $W pred ZS_rec_sub --hist y_rec $O
for j in $(seq 0 9); do cf $REAL $W pred ZS_rdrawm$j --hist rdrawm$j $O; done
cf $REAL $W pred FTi_imp28_sub --hist y_imp28 $O --ckpt $CKI
for j in $(seq 0 9); do cf $REAL $W pred FTi_rdrawm$j --hist rdrawm$j $O --ckpt $CKI; done
ev U2 $REAL $W/pred out_U2_real --mode real --rand_n 500 --ens ZS_ens10=ZS_rdrawm,FTi_ens10=FTi_rdrawm,ZS_injens10=ZS_injdraw \
   --pairs ZS_ens10:ZS_imp28_sub,ZS_imp28_sub:ZS_rec_sub,FTi_ens10:FTi_imp28_sub,FTi_imp28_sub:ZS_imp28_sub,FTi_ens10:ZS_ens10 \
   --title "U2: uncertainty ensemble on REAL data (random 500 + all >30% U-share series), 10 histories"
echo "$(date +%T) U2 main DONE" >> $ST
# pseudo-censoring injection (ZS): 20% of uncensored days in the last 60 history days get a simulated recovered value
cf $REAL $W pred ZS_inj_sub --hist y_inj $O
for j in $(seq 0 9); do cf $REAL $W pred ZS_injdraw$j --hist injdraw$j $O; done
ev U2 $REAL $W/pred out_U2_real --mode real --rand_n 500 --ens ZS_ens10=ZS_rdrawm,FTi_ens10=FTi_rdrawm,ZS_injens10=ZS_injdraw \
   --pairs ZS_ens10:ZS_imp28_sub,ZS_imp28_sub:ZS_rec_sub,FTi_ens10:FTi_imp28_sub,FTi_imp28_sub:ZS_imp28_sub,FTi_ens10:ZS_ens10,ZS_inj_sub:ZS_imp28_sub,ZS_injens10:ZS_inj_sub,ZS_injens10:ZS_imp28_sub \
   --title "U2: uncertainty ensemble on REAL data (random 500 + all >30% U-share series), 10 histories, with pseudo-censoring injection"
echo "$(date +%T) U2 DONE" >> $ST
