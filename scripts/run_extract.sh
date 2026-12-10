#!/bin/bash
# Feature extraction, sharded over a GPU list (a GPU may appear twice to run two shards on it).
# usage: bash scripts/run_extract.sh <model_dir> <feat_out> <nus|maplm> "<gpu list>" <vis_layers> [extra extract.py args]
cd ~/dv
source venv/bin/activate
MODEL=$1; OUT=$2; GROUP=$3; GPUS=($4); VL=$5; shift 5; EXTRA="$@"
if [ "$GROUP" = nus ]; then
  FR=data_proc/nus_frames.jsonl
  QS="data_proc/nuscenes_qa_train.jsonl data_proc/nuscenes_qa_val.jsonl data_proc/nuscenes_qa_test.jsonl data_proc/drivelm_train.jsonl data_proc/drivelm_val.jsonl data_proc/drivelm_test.jsonl"
  VOC="nuscenes_qa:data_proc/nuscenes_qa_vocab.json drivelm:data_proc/drivelm_vocab.json"
else
  FR=data_proc/maplm_frames.jsonl
  QS="data_proc/maplm_train.jsonl data_proc/maplm_val.jsonl data_proc/maplm_test.jsonl"
  VOC="maplm:data_proc/maplm_vocab.json"
fi
N=${#GPUS[@]}
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup python -u src/extract.py --model $MODEL --frames $FR --questions $QS --vocab $VOC \
    --img_root data/img --out $OUT --vis_layers $VL --shard $i --nshards $N $EXTRA > logs/extract_$(basename $OUT)_$i.log 2>&1 &
done
wait
echo "EXTRACT_DONE $OUT $(ls $OUT/q | wc -l)"
