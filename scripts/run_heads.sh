#!/bin/bash
# Zero-shot scoring and all readout heads on one feature set.
# usage: bash scripts/run_heads.sh <feat_dir> <dataset> <gpu> <seeds e.g. "0 1 2"> [extra train_head args]
cd ~/dv
source venv/bin/activate
FEAT=$1; DS=$2; GPU=$3; SEEDS=($4); shift 4; EXTRA="$@"
RES=results/$(basename $FEAT)/$DS
mkdir -p $RES logs
CUDA_VISIBLE_DEVICES=$GPU python -u src/eval_zeroshot.py --feat $FEAT --data data_proc --ds $DS --out $RES/zeroshot > logs/zs_$(basename $FEAT)_$DS.log 2>&1
for s in "${SEEDS[@]}"; do
  for H in VFR FLAT PROBE_LIN PROBE_MLP; do
    CUDA_VISIBLE_DEVICES=$GPU python -u src/train_head.py --feat $FEAT --data data_proc --ds $DS --head $H --seed $s --out $RES $EXTRA \
      > logs/head_$(basename $FEAT)_${DS}_${H}_s$s.log 2>&1 &
  done
  CUDA_VISIBLE_DEVICES=$GPU python -u src/train_head.py --feat $FEAT --data data_proc --ds $DS --head BLIND --seed $s --out $RES $EXTRA \
    > logs/head_$(basename $FEAT)_${DS}_BLIND_s$s.log 2>&1 &
  wait
done
echo ALLDONE
