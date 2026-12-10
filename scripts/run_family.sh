#!/bin/bash
# One further model family, same protocol as the Qwen2.5-VL-7B run: view-isolated question states at four layers of
# about the same relative depth (0.57 to 0.89 of the decoder), standard question states for the middle-layer probe,
# zero-shot scores, then five heads with three seeds on each benchmark (the three benchmarks train in parallel).
# usage: bash scripts/run_family.sh <tag> <model_dir> <feat_root> <view_layers> <q_every> "<extract gpus>" <view_rows> "<3 train gpus>"
# e.g.   bash scripts/run_family.sh idf8b weights_base/Idefics3-8B-Llama3 feats 18,22,25,29 16 "1 2 3" 32 "1 2 3"
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TAG=$1; M=$2; FD=$3; VL=$4; QE=$5; GP=$6; VR=$7; TG=($8)
mkdir -p $FD logs tmp results/$TAG
EX="--view_states $VL --view_rows $VR --both --no_vis --no_text --q_every $QE"
for g in nus maplm; do
  [ "$FD" != feats ] && ln -sfn $(realpath $FD)/${TAG}_$g feats/${TAG}_$g
  bash scripts/run_extract.sh $M $FD/${TAG}_$g $g "$GP" mid $EX
done
for p in "${TAG}_nus nuscenes_qa" "${TAG}_nus drivelm" "${TAG}_maplm maplm"; do set -- $p
  python src/eval_zeroshot.py --feat feats/$1 --data data_proc --ds $2 --out results/$TAG/$2 > logs/zs_$1_$2.log 2>&1; done
bash scripts/run_multi.sh ${TG[0]} $TAG cfg_7b "${TAG}_maplm:maplm" --qv_feat_same &
bash scripts/run_multi.sh ${TG[1]} $TAG cfg_7b "${TAG}_nus:nuscenes_qa" --qv_feat_same &
bash scripts/run_multi.sh ${TG[2]} $TAG cfg_7b "${TAG}_nus:drivelm" --qv_feat_same &
wait
for d in nuscenes_qa drivelm maplm; do python src/aggregate.py results/$TAG/$d data_proc --ref VSR_POOL > results/seeds${TAG}_$d.txt 2>&1; done
echo "RUNFAMILY_DONE $TAG"
