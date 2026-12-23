#!/bin/bash
# tau figure: calib_s0, test dt>=2025-04-15, ctx 256, one-day-ahead; ZS and FT (A_s0 checkpoints, no retraining); 2 queues
cd ${WORK:-$HOME/chronos_work}/follow
export CHRONOS_MODEL=$HOME/chronos_work/models/chronos-2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/chronos_work:$HOME/chronos_work/follow
PY=${WORK:-$HOME/chronos_work}/venv/bin/python; ST=$PWD/status_T.txt; mkdir -p logs; P=calib_s0.parquet; W=T_s0
run() { local tag=$1; shift; echo "$(date +%T) start $tag" >> $ST; /usr/bin/time -f "%e s" -a -o $ST "$@" > logs/$tag.log 2>&1; echo "$(date +%T) exit $? $tag" >> $ST; }
cf() { local name=$1; shift; run T_s0_pred_$name $PY T_s0/run_tau.py $P $W --stage pred --name $name "$@"; }
( cf ZS_rec --hist y_rec; cf FT_rec --hist y_rec --ckpt $PWD/A_s0/ckpt/FT_rec ) &
( cf ZS_imp28 --hist y_imp28; cf FT_imp28 --hist y_imp28 --ckpt $PWD/A_s0/ckpt/FT_imp28 ) &
wait
run eval_T_s0 $PY T_s0/eval_tau.py $P T_s0/pred T_s0/out
echo "$(date +%T) ALL DONE" >> $ST
