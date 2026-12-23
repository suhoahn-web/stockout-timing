#!/bin/bash
# Follow-up blocks A-E (coordinator order). Runs alongside real7; one model per process.
cd ${WORK:-$HOME/chronos_work}/follow
export CHRONOS_MODEL=$HOME/chronos_work/models/chronos-2 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/chronos_work
PY=${WORK:-$HOME/chronos_work}/venv/bin/python; ST=$PWD/status.txt; mkdir -p logs
S0=$PWD/calib_s0.parquet; S1=$PWD/calib_s1.parquet; REAL=${WORK:-$HOME/chronos_work}/real7/real_panel.parquet; R7=${WORK:-$HOME/chronos_work}/real7/run/pred
run() { local tag=$1; shift; echo "$(date +%T) start $tag" >> $ST; /usr/bin/time -f "%e s" -a -o $ST "$@" > logs/$tag.log 2>&1; echo "$(date +%T) exit $? $tag" >> $ST; }
cf() { local panel=$1 work=$2 stage=$3 name=$4; shift 4; run ${work}_${stage}_$name $PY chronos_follow.py $panel $work --stage $stage --name $name "$@"; }
ev() { run eval_$1 $PY eval_follow.py "${@:2}"; }
waitfor() { while [ ! -f "$1" ]; do sleep 60; done; }
# ---- A: calibrated panel, truth known
for s in 0 1; do P=calib_s$s.parquet; W=A_s$s
  [ $s = 0 ] && { cf $P $W pred ZS_oracle --hist demand; cf $P $W pred ZS_impem --hist y_impem; }
  cf $P $W pred ZS_rec --hist y_rec; cf $P $W pred ZS_imp28 --hist y_imp28
  cf $P $W fit FT_rec; cf $P $W fit FT_imp28 --ft_lvl lvl28 --ft_dist nb
  cf $P $W pred FT_rec --hist y_rec --ckpt FT_rec; cf $P $W pred FT_imp28 --hist y_imp28 --ckpt FT_imp28
  ev A_s$s $P $W/pred out_A_s$s --mode calib --title "A: Chronos-2 on calibrated semi-synthetic seed $s (truth = demand)" \
     --pairs FT_imp28:FT_rec,ZS_imp28:ZS_rec,ZS_impem:ZS_imp28,FT_rec:ZS_rec,FT_imp28:ZS_imp28,ZS_rec:ZS_oracle
done
echo "$(date +%T) BLOCK A DONE" >> $ST
# ---- B: recovery uncertainty, 20 stochastic histories, ZS, 500-series subset of calib_s0
cf calib_s0.parquet B_s0 pred ZS_imp28_sub --hist y_imp28 --series_n 500
cf calib_s0.parquet B_s0 pred ZS_oracle_sub --hist demand --series_n 500
for j in $(seq 0 19); do cf calib_s0.parquet B_s0 pred draw$j --hist draw$j --series_n 500; done
ev B calib_s0.parquet B_s0/pred out_B_s0 --mode calib --ens ZS_imp28_ens20=draw --pairs ZS_imp28_ens20:ZS_imp28_sub \
   --title "B: recovery uncertainty, mean of 20 stochastic histories vs single fill (calib_s0, 500 series, ZS)"
echo "$(date +%T) BLOCK B DONE" >> $ST
# ---- C: second foundation models (zero-shot, no covariates), real panel and calib_s0
for m in timesfm moirai; do E=$([ $m = timesfm ] && echo tsfm || echo moirai)
  for h in y_rec y_imp28; do
    run C_real_${m}_$h ${CONDA_ROOT:-$HOME/miniconda3}/envs/$E/bin/python fm_zs.py $m $REAL C_real/pred/${m}_$h.parquet --hist $h
    run C_s0_${m}_$h ${CONDA_ROOT:-$HOME/miniconda3}/envs/$E/bin/python fm_zs.py $m $S0 C_s0/pred/${m}_$h.parquet --hist $h
  done; done
ln -sf $PWD/A_s0/pred/ZS_rec.parquet C_s0/pred/chronos_y_rec.parquet; ln -sf $PWD/A_s0/pred/ZS_imp28.parquet C_s0/pred/chronos_y_imp28.parquet
waitfor $R7/ZS_imp28.parquet; ln -sf $R7/ZS_rec.parquet C_real/pred/chronos_y_rec.parquet; ln -sf $R7/ZS_imp28.parquet C_real/pred/chronos_y_imp28.parquet
PR=timesfm_y_imp28:timesfm_y_rec,moirai_y_imp28:moirai_y_rec,chronos_y_imp28:chronos_y_rec
ev C_s0 calib_s0.parquet C_s0/pred out_C_s0 --mode calib --pairs $PR --title "C: second foundation models, calib_s0 (truth = demand)"
ev C_real $REAL C_real/pred out_C_real --mode real --pairs $PR --title "C: second foundation models, real FreshRetailNet"
echo "$(date +%T) BLOCK C DONE" >> $ST
# ---- D: Gamma shape K for the U-day fill, real panel, ZS
for K in 1.5 6; do cf $REAL D_real pred ZS_impK$K --hist y_impK$K; done
ln -sf $R7/ZS_imp28.parquet D_real/pred/ZS_impK3.parquet; ln -sf $R7/ZS_rec.parquet D_real/pred/ZS_rec.parquet
ev D $REAL D_real/pred out_D_real --mode real --pairs ZS_impK1.5:ZS_impK3,ZS_impK6:ZS_impK3,ZS_impK3:ZS_rec \
   --title "D: Gamma shape K of the U-day fill (real panel, Chronos-2 ZS; K3 = ZS_imp28)"
echo "$(date +%T) BLOCK D DONE" >> $ST
# ---- E: context length and recovery noise, calib_s0, ZS
for c in 128 512; do cf calib_s0.parquet E_s0 pred ZS_rec_ctx$c --hist y_rec --ctx $c; cf calib_s0.parquet E_s0 pred ZS_imp28_ctx$c --hist y_imp28 --ctx $c; done
cf calib_s0.parquet E_s0 pred ZS_rec_noise --hist y_rec_noise; cf calib_s0.parquet E_s0 pred ZS_imp28_noise --hist y_imp28_noise
for v in ZS_rec ZS_imp28 ZS_oracle; do ln -sf $PWD/A_s0/pred/$v.parquet E_s0/pred/${v}_ctx256.parquet; done
ev E calib_s0.parquet E_s0/pred out_E_s0 --mode calib --title "E: context length and recovery noise (calib_s0, Chronos-2 ZS)" \
   --pairs ZS_imp28_ctx128:ZS_rec_ctx128,ZS_imp28_ctx512:ZS_rec_ctx512,ZS_imp28_ctx256:ZS_rec_ctx256,ZS_imp28_noise:ZS_rec_noise,ZS_rec_noise:ZS_rec_ctx256,ZS_imp28_noise:ZS_imp28_ctx256,ZS_imp28_ctx512:ZS_imp28_ctx256,ZS_imp28_ctx128:ZS_imp28_ctx256
echo "$(date +%T) ALL DONE" >> $ST
