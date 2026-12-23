#!/bin/bash
# Uncertainty follow-up (U1); max 2 queues at once
cd ${WORK:-$HOME/chronos_work}/follow
export CHRONOS_MODEL=$HOME/chronos_work/models/chronos-2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/chronos_work
PY=${WORK:-$HOME/chronos_work}/venv/bin/python; ST=$PWD/status_U1.txt; mkdir -p logs
S0=$PWD/calib_s0.parquet; S1=$PWD/calib_s1.parquet; REAL=${WORK:-$HOME/chronos_work}/real7/real_panel.parquet; R7=${WORK:-$HOME/chronos_work}/real7/run/pred
run() { local tag=$1; shift; echo "$(date +%T) start $tag" >> $ST; /usr/bin/time -f "%e s" -a -o $ST "$@" > logs/$tag.log 2>&1; echo "$(date +%T) exit $? $tag" >> $ST; }
cf() { local panel=$1 work=$2 stage=$3 name=$4; shift 4; run ${work}_${stage}_$name $PY chronos_follow.py $panel $work --stage $stage --name $name "$@"; }
ev() { run eval_$1 $PY eval_follow.py "${@:2}"; }
waitfor() { while [ ! -f "$1" ]; do sleep 60; done; }
# ---- U1: calibrated panels (truth known), fine-tuning with uncertainty; 500-series subset as B/B2; 10 histories
for s in 0 1; do P=calib_s$s.parquet; W=U_s$s; CKI=$PWD/A_s$s/ckpt/FT_imp28; CKM=$PWD/$W/ckpt/FT_mi
  cf $P $W fit FT_mi --ft_lvl lvl28 --ft_dist nb --ft_mode mi
  cf $P $W pred FTi_imp28_sub --hist y_imp28 --series_n 500 --ckpt $CKI
  cf $P $W pred FTmi_imp28_sub --hist y_imp28 --series_n 500 --ckpt $CKM
  for j in $(seq 0 9); do cf $P $W pred FTmi_drawm$j --hist drawm$j --series_n 500 --ckpt $CKM; done
  for j in $(seq 0 9); do cf $P $W pred FTi_drawm$j --hist drawm$j --series_n 500 --ckpt $CKI; done
  if [ $s = 0 ]; then ln -sf $PWD/B_s0/pred/ZS_imp28_sub.parquet $W/pred/ZS_imp28_sub.parquet; ln -sf $PWD/B_s0/pred/ZS_oracle_sub.parquet $W/pred/ZS_oracle_sub.parquet
    for j in $(seq 0 9); do ln -sf $PWD/B2_s0/pred/drawm$j.parquet $W/pred/ZS_drawm$j.parquet; done
  else cf $P $W pred ZS_imp28_sub --hist y_imp28 --series_n 500; for j in $(seq 0 9); do cf $P $W pred ZS_drawm$j --hist drawm$j --series_n 500; done; fi
  ev U1_s$s $P $W/pred out_U1_s$s --mode calib --ens ZS_ens10=ZS_drawm,FTi_ens10=FTi_drawm,FTmi_ens10=FTmi_drawm \
     --pairs ZS_ens10:ZS_imp28_sub,FTi_imp28_sub:ZS_imp28_sub,FTi_ens10:FTi_imp28_sub,FTmi_imp28_sub:FTi_imp28_sub,FTmi_ens10:FTmi_imp28_sub,FTmi_ens10:FTi_ens10,FTi_ens10:ZS_ens10,FTmi_ens10:ZS_ens10 \
     --title "U1: uncertainty in fine-tuning and inference, calib_s$s (truth = demand), 500 series, 10 histories"
  echo "$(date +%T) U1 s$s DONE" >> $ST
done
echo "$(date +%T) U1 DONE" >> $ST
