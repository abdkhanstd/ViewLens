#!/bin/bash
# Resume after the loss of GPU 0: finish shard 0 on GPU 1 beside shard 1, then run the seed-0 pilot on GPU 1.
cd ~/dv
source venv/bin/activate
MODEL=weights_base/Qwen2.5-VL-3B-Instruct; OUT=feats/q3b_nus
CUDA_VISIBLE_DEVICES=1 python -u src/extract.py --model $MODEL --frames data_proc/nus_frames.jsonl \
  --questions data_proc/nuscenes_qa_train.jsonl data_proc/nuscenes_qa_val.jsonl data_proc/nuscenes_qa_test.jsonl \
              data_proc/drivelm_train.jsonl data_proc/drivelm_val.jsonl data_proc/drivelm_test.jsonl \
  --vocab nuscenes_qa:data_proc/nuscenes_qa_vocab.json drivelm:data_proc/drivelm_vocab.json \
  --img_root data/img --out $OUT --vis_layers 0,mid,twothird --shard 0 --nshards 2 > logs/extract_q3b_nus_0b.log 2>&1
while pgrep -f "extract.py.*q3b_nus --vis_layers 0,mid,twothird --shard 1" > /dev/null; do sleep 30; done
echo "EXTRACT_DONE $(ls $OUT/q | wc -l) question files"
bash scripts/run_heads.sh $OUT nuscenes_qa 1 "0" &
bash scripts/run_heads.sh $OUT drivelm 1 "0" &
wait
python src/aggregate.py results/q3b_nus/nuscenes_qa data_proc --ref VFR
python src/aggregate.py results/q3b_nus/drivelm data_proc --ref VFR
echo PILOT_DONE
