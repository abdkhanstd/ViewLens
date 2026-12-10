#!/bin/bash
# Trains a list of head configurations on one feature load per dataset, datasets one after another (shared-server RAM).
# usage: bash scripts/run_multi.sh <gpu> <out_subfolder> <cfg prefix> "<feat:ds> ..." [--qv_feat_same]
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR=$HOME/tmp
G=$1; SUB=$2; CFG=$3; shift 3
for fd in $1; do
  F=${fd%%:*}; D=${fd##*:}
  QV=""; [ "$2" = "--qv_feat_same" ] && QV="--qv_feat feats/$F"
  mkdir -p results/$SUB/$D
  CUDA_VISIBLE_DEVICES=$G python -u src/train_head.py --feat feats/$F --data data_proc --ds $D --out results/$SUB/$D --configs scripts/${CFG}_$D.json $QV \
    > logs/multi_${SUB}_$D.log 2>&1
  echo "MULTI_DONE $SUB $D $(date)"
done
