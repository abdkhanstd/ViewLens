#!/bin/bash
# Runs head-training jobs from a list with a cap on concurrent jobs (the shared server has limited free RAM).
# usage: bash scripts/run_queue.sh <jobs.txt> <max_parallel>   job line: feat ds head seed gpu
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
run1() {
  set -- $1
  [ -f results/$1/$2/${2}_${3}_s$4/metrics.json ] && exit 0
  mkdir -p results/$1/$2
  CUDA_VISIBLE_DEVICES=$5 python -u src/train_head.py --feat feats/$1 --data data_proc --ds $2 --head $3 --seed $4 --out results/$1/$2 > logs/head_$1_$2_$3_s$4.log 2>&1
}
export -f run1
xargs -a $1 -P $2 -I{} bash -c 'run1 "{}"'
for p in "q3b_nus nuscenes_qa" "q3b_nus drivelm" "q3b_maplm maplm"; do set -- $p; python src/aggregate.py results/$1/$2 data_proc --ref VSR_POOL > results/seeds_$2.txt 2>&1; done
echo QUEUE_DONE
