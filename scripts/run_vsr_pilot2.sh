#!/bin/bash
# Restart of the seed-0 VSR comparison for DriveLM and MAPLM with CPU threads capped per process
# (eight concurrent trainers with default threading made DriveLM epochs take about 5000 s).
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
HEADS="VSR VSR_POOL STACK STACKC"
vacc() {
  for f in $1/*/metrics.json; do python -c "import json,sys; m=json.load(open('$f')); print(f\"{m['head']:12s} {m['ops']:18s} val {100*m['val']['acc']:.2f} test {100*m['test']['acc']:.2f} ece {100*m['test']['ece']:.2f} params {m['params']}\")"; done
}
heads() {  # feat ds gpu
  mkdir -p results/$1/$2
  for h in $HEADS; do
    CUDA_VISIBLE_DEVICES=$3 python -u src/train_head.py --feat feats/$1 --data data_proc --ds $2 --head $h --seed 0 --out results/$1/$2 > logs/head_$1_$2_${h}_s0.log 2>&1 &
  done
  wait
  vacc results/$1/$2 > results/vsr_pilot_$2.txt
}
heads q3b_nus drivelm 7 &
heads q3b_maplm maplm 4 &
while pgrep -f "[t]rain_head.py.*nuscenes_qa" > /dev/null; do sleep 60; done
vacc results/q3b_nus/nuscenes_qa > results/vsr_pilot_nuscenes_qa.txt
wait
echo VSR_PILOT_DONE
