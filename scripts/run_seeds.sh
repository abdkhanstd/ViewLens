#!/bin/bash
# Seeds for the main comparison. usage: bash scripts/run_seeds.sh <feat> <ds> <gpu> "<seeds>" "<heads>"
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
F=$1; DS=$2; G=$3; SEEDS=$4; HEADS=$5
mkdir -p results/$F/$DS
for s in $SEEDS; do
  for h in $HEADS; do
    [ -f results/$F/$DS/${DS}_${h}_s$s/metrics.json ] && continue
    CUDA_VISIBLE_DEVICES=$G python -u src/train_head.py --feat feats/$F --data data_proc --ds $DS --head $h --seed $s --out results/$F/$DS > logs/head_${F}_${DS}_${h}_s$s.log 2>&1 &
  done
  wait
done
python src/aggregate.py results/$F/$DS data_proc --ref VSR_POOL > results/seeds_$DS.txt 2>&1
echo "SEEDS_DONE $DS"
