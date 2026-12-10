#!/bin/bash
# LoRA fine-tuning baseline for one dataset on one GPU: train, score val and test with the adapter merged,
# then closed-vocabulary evaluation with temperature fit on val (same protocol as the zero-shot baseline).
# usage: bash scripts/run_lora.sh <ds> <gpu> <epochs>
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
DS=$1; G=$2; EP=${3:-2}
M3=weights_base/Qwen2.5-VL-3B-Instruct
if [ $DS = maplm ]; then FR=data_proc/maplm_frames.jsonl; else FR=data_proc/nus_frames.jsonl; fi
A=weights_lora/lora3b_$DS
[ -f $A/adapter_config.json ] || CUDA_VISIBLE_DEVICES=$G python -u src/lora_train.py --model $M3 --data data_proc --ds $DS --frames $FR \
  --img_root data/img --out $A --epochs $EP > logs/lora_train_$DS.log 2>&1
CUDA_VISIBLE_DEVICES=$G python -u src/extract.py --model $M3 --lora $A --no_vis --frames $FR --questions data_proc/${DS}_val.jsonl data_proc/${DS}_test.jsonl \
  --vocab $DS:data_proc/${DS}_vocab.json --img_root data/img --out feats/lora3b_$DS > logs/lora_extract_$DS.log 2>&1
python src/eval_zeroshot.py --feat feats/lora3b_$DS --data data_proc --ds $DS --out results/lora3b --tag ${DS}_LORA > logs/lora_eval_$DS.log 2>&1
echo "LORA_DONE $DS $(date)"
