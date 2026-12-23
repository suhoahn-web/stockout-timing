#!/bin/bash
# Follow-up blocks A-E (coordinator order). Runs alongside real7; one model per process.
cd ${WORK:-$HOME/chronos_work}/follow
export CHRONOS_MODEL=$HOME/chronos_work/models/chronos-2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/chronos_work
PY=${WORK:-$HOME/chronos_work}/venv/bin/python; ST=$PWD/status_B2.txt; mkdir -p logs
S0=$PWD/calib_s0.parquet; S1=$PWD/calib_s1.parquet; REAL=${WORK:-$HOME/chronos_work}/real7/real_panel.parquet; R7=${WORK:-$HOME/chronos_work}/real7/run/pred
run() { local tag=$1; shift; echo "$(date +%T) start $tag" >> $ST; /usr/bin/time -f "%e s" -a -o $ST "$@" > logs/$tag.log 2>&1; echo "$(date +%T) exit $? $tag" >> $ST; }
cf() { local panel=$1 work=$2 stage=$3 name=$4; shift 4; run ${work}_${stage}_$name $PY chronos_follow.py $panel $work --stage $stage --name $name "$@"; }
ev() { run eval_$1 $PY eval_follow.py "${@:2}"; }
waitfor() { while [ ! -f "$1" ]; do sleep 60; done; }
# ---- B2: mean-preserving recovery draws (drawm) and rec-only randomness (drawr); starts when real7 finishes
until grep -q "ALL DONE" ${WORK:-$HOME/chronos_work}/real7/run/status.txt; do sleep 120; done
for j in $(seq 0 19); do cf calib_s0.parquet B2_s0 pred drawm$j --hist drawm$j --series_n 500; done
for j in $(seq 0 19); do cf calib_s0.parquet B2_s0 pred drawr$j --hist drawr$j --series_n 500; done
for f in B_s0/pred/*.parquet; do n=$(basename $f); case $n in draw*) ln -sf $PWD/$f B2_s0/pred/orig_$n;; *) ln -sf $PWD/$f B2_s0/pred/$n;; esac; done
ev B2 calib_s0.parquet B2_s0/pred out_B2_s0 --mode calib --ens ens_orig=orig_draw,ens_mean=drawm,ens_reconly=drawr \
   --pairs ens_mean:ZS_imp28_sub,ens_reconly:ZS_imp28_sub,ens_orig:ens_mean,ens_mean:ens_reconly,ens_orig:ZS_imp28_sub \
   --title "B2: recovery uncertainty decomposed (calib_s0, 500 series, ZS): orig = block B draws, mean = mean-preserving rec draws + NB U draws, reconly = mean-preserving rec draws + fixed U conditional mean"
echo "$(date +%T) BLOCK B2 DONE" >> $ST
