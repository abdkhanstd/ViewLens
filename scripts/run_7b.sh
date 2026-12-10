#!/bin/bash
# Second backbone (Qwen2.5-VL-7B). Waits until the robustness study has deleted its features (shared disk), then
# extracts view-isolated question states at 4 layers (same relative depth as the 3B layer set 21-33 of 36) and the
# standard question states without visual tokens (zero-shot scores and greedy answers), then trains the heads.
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
until grep -q ROBUST_ALL_DONE logs/robust.log; do sleep 300; done
M7=weights_base/Qwen2.5-VL-7B-Instruct
GP=${1:-"3 3 4 4 5 5 6 6 7 7"}
EX="--view_states 16,19,22,25 --view_rows 64 --both --no_vis --no_text --q_every 14"
bash scripts/run_extract.sh $M7 feats/q7b_nus nus "$GP" mid $EX
bash scripts/run_extract.sh $M7 feats/q7b_maplm maplm "$GP" mid $EX
mkdir -p results/q7b
for p in "q7b_nus nuscenes_qa" "q7b_nus drivelm" "q7b_maplm maplm"; do set -- $p
  python src/eval_zeroshot.py --feat feats/$1 --data data_proc --ds $2 --out results/q7b/$2 > logs/zs_$1_$2.log 2>&1; done
bash scripts/run_multi.sh 3 q7b cfg_7b "q7b_maplm:maplm q7b_nus:nuscenes_qa q7b_nus:drivelm" --qv_feat_same
for d in nuscenes_qa drivelm maplm; do python src/aggregate.py results/q7b/$d data_proc --ref VSR_POOL > results/seeds7b_$d.txt 2>&1; done
echo RUN7B_DONE
