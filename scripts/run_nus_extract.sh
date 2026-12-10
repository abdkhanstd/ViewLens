#!/bin/bash
# Feature extraction for the nuScenes-based datasets (NuScenes-QA and DriveLM share the frames).
# usage: bash scripts/run_nus_extract.sh <model_dir> <feat_out> <gpu_list e.g. "0 1">
set -e
cd ~/dv
source venv/bin/activate
MODEL=$1; OUT=$2; GPUS=($3)
N=${#GPUS[@]}
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup python -u src/extract.py --model $MODEL --frames data_proc/nus_frames.jsonl \
    --questions data_proc/nuscenes_qa_train.jsonl data_proc/nuscenes_qa_val.jsonl data_proc/nuscenes_qa_test.jsonl \
                data_proc/drivelm_train.jsonl data_proc/drivelm_val.jsonl data_proc/drivelm_test.jsonl \
    --vocab nuscenes_qa:data_proc/nuscenes_qa_vocab.json drivelm:data_proc/drivelm_vocab.json \
    --img_root data/img --out $OUT --vis_layers 0,mid,twothird --shard $i --nshards $N ${EXTRA} > logs/extract_$(basename $OUT)_$i.log 2>&1 &
done
wait
echo ALLDONE
