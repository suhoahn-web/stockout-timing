#!/bin/bash
# Follow-up blocks A-E (coordinator order). Runs alongside real7; one model per process.
cd ${WORK:-$HOME/chronos_work}/follow
export CHRONOS_MODEL=$HOME/chronos_work/models/chronos-2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/chronos_work
PY=${WORK:-$HOME/chronos_work}/venv/bin/python; ST=$PWD/status_B.txt; mkdir -p logs
S0=$PWD/calib_s0.parquet; S1=$PWD/calib_s1.parquet; REAL=${WORK:-$HOME/chronos_work}/real7/real_panel.parquet; R7=${WORK:-$HOME/chronos_work}/real7/run/pred
run() { local tag=$1; shift; echo "$(date +%T) start $tag" >> $ST; /usr/bin/time -f "%e s" -a -o $ST "$@" > logs/$tag.log 2>&1; echo "$(date +%T) exit $? $tag" >> $ST; }
cf() { local panel=$1 work=$2 stage=$3 name=$4; shift 4; run ${work}_${stage}_$name $PY chronos_follow.py $panel $work --stage $stage --name $name "$@"; }
ev() { run eval_$1 $PY eval_follow.py "${@:2}"; }
waitfor() { while [ ! -f "$1" ]; do sleep 60; done; }
# ---- B: recovery uncertainty, 20 stochastic histories, ZS, 500-series subset of calib_s0
cf calib_s0.parquet B_s0 pred ZS_imp28_sub --hist y_imp28 --series_n 500
cf calib_s0.parquet B_s0 pred ZS_oracle_sub --hist demand --series_n 500
for j in $(seq 0 19); do cf calib_s0.parquet B_s0 pred draw$j --hist draw$j --series_n 500; done
ev B calib_s0.parquet B_s0/pred out_B_s0 --mode calib --ens ZS_imp28_ens20=draw --pairs ZS_imp28_ens20:ZS_imp28_sub \
   --title "B: recovery uncertainty, mean of 20 stochastic histories vs single fill (calib_s0, 500 series, ZS)"
echo "$(date +%T) BLOCK B DONE" >> $ST
