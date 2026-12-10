#!/bin/bash
# Second model family (InternVL3-2B, 28 decoder layers, Qwen2.5 language model with 1-D RoPE). Same protocol as the
# Qwen2.5-VL-7B run: view-isolated question states at layers 16,19,22,25 (same relative depth), standard question
# states for the probe at the middle layer, zero-shot scores, then five heads with three seeds on each benchmark.
# Model and features live on a large data disk ($DATA_DISK) and the features are linked into feats/.
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
DD=${DATA_DISK:?set DATA_DISK to a folder on a large disk}
M=$DD/weights_base/InternVL3-2B-hf
FD=$DD/feats
GP=${1:-"0 0 1 1 2 2 3 3 4 4 5 5 6 6 7 7"}
EX="--view_states 16,19,22,25 --view_rows 64 --both --no_vis --no_text --q_every 14"
for g in nus maplm; do
  ln -sfn $FD/iv2b_$g feats/iv2b_$g
  bash scripts/run_extract.sh $M $FD/iv2b_$g $g "$GP" mid $EX
done
mkdir -p results/iv2b
for p in "iv2b_nus nuscenes_qa" "iv2b_nus drivelm" "iv2b_maplm maplm"; do set -- $p
  python src/eval_zeroshot.py --feat feats/$1 --data data_proc --ds $2 --out results/iv2b/$2 > logs/zs_$1_$2.log 2>&1; done
# the three benchmarks train in parallel on three GPUs (features of the 2B model are small enough for RAM)
bash scripts/run_multi.sh 0 iv2b cfg_7b "iv2b_maplm:maplm" --qv_feat_same &
bash scripts/run_multi.sh 1 iv2b cfg_7b "iv2b_nus:nuscenes_qa" --qv_feat_same &
bash scripts/run_multi.sh 2 iv2b cfg_7b "iv2b_nus:drivelm" --qv_feat_same &
wait
for d in nuscenes_qa drivelm maplm; do python src/aggregate.py results/iv2b/$d data_proc --ref VSR_POOL > results/seedsiv2b_$d.txt 2>&1; done
echo RUNIV2B_DONE
