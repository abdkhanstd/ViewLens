#!/bin/bash
# Pilot server (GPUs 4 and 7): 3B features for all three datasets and the seed-0 pilot of every head.
cd ~/dv
source venv/bin/activate
until grep -q SETUP_DONE logs_setup.txt; do sleep 60; done
M3=weights_base/Qwen2.5-VL-3B-Instruct
bash scripts/run_extract.sh $M3 feats/q3b_nus nus "4 4 7 7" 0,mid
(bash scripts/run_heads.sh feats/q3b_nus nuscenes_qa 4 "0"; python src/aggregate.py results/q3b_nus/nuscenes_qa data_proc --ref VFR > results/pilot_nuscenes_qa.txt 2>&1) &
(bash scripts/run_heads.sh feats/q3b_nus drivelm 7 "0"; python src/aggregate.py results/q3b_nus/drivelm data_proc --ref VFR > results/pilot_drivelm.txt 2>&1) &
bash scripts/run_extract.sh $M3 feats/q3b_maplm maplm "4 7" mid
wait
bash scripts/run_heads.sh feats/q3b_maplm maplm 4 "0"
python src/aggregate.py results/q3b_maplm/maplm data_proc --ref VFR > results/pilot_maplm.txt 2>&1
echo PILOT_DONE
