#!/bin/bash
# Head-training queue with per-job tags and extra arguments, capped concurrency (shared-server RAM).
# usage: bash scripts/run_queue2.sh <jobs.txt> <max_parallel> <results subfolder>
# job line: feat ds head seed gpu tag [extra train_head.py args]
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 SUB=$3
run1() {
  set -- $1
  F=$1; D=$2; H=$3; S=$4; G=$5; T=$6; shift 6
  [ -f results/$SUB/$D/$T/metrics.json ] && exit 0
  mkdir -p results/$SUB/$D
  CUDA_VISIBLE_DEVICES=$G python -u src/train_head.py --feat feats/$F --data data_proc --ds $D --head $H --seed $S --out results/$SUB/$D --tag $T "$@" > logs/head_${SUB}_$T.log 2>&1
}
export -f run1
xargs -a $1 -P $2 -I{} bash -c 'run1 "{}"'
echo "QUEUE2_DONE $1 $(date)"
