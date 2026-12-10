#!/bin/bash
# Seed-0 test of the view-isolated state readout against joint-state readouts with the same layers.
# Waits for the MAPLM feature extraction, starts the MAPLM view-state extraction, then trains heads as features arrive.
cd ~/dv
source venv/bin/activate
M3=weights_base/Qwen2.5-VL-3B-Instruct
HEADS="VSR VSR_POOL STACK STACKC"
vacc() {  # validation and test accuracy of every run in a results folder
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
until grep -q "EXTRACT_DONE feats/q3b_maplm" logs/run_pilot.log 2>/dev/null; do sleep 60; done
bash scripts/run_extract.sh $M3 feats/q3b_maplm_v maplm "4 7" mid --view_states 21,24,27,30,33 --view_rows 128 > logs/run_extract_maplm_v.log 2>&1 &
until grep -q EXTRACT_DONE logs/run_extract_v.log 2>/dev/null; do sleep 60; done
heads q3b_nus nuscenes_qa 4 &
heads q3b_nus drivelm 7 &
wait
until grep -q EXTRACT_DONE logs/run_extract_maplm_v.log 2>/dev/null; do sleep 60; done
heads q3b_maplm maplm 4
echo VSR_PILOT_DONE
