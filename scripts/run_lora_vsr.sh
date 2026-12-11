#!/bin/bash
# ViewLens on the LoRA-adapted backbone (DriveLM): view-isolated readings of the merged LoRA model, then the
# ViewLens head and the depth stack with the prior contrast on these readings, and the camera attribution check.
# usage: bash scripts/run_lora_vsr.sh "<gpu list, one extraction shard per entry>" "<seeds>"
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
GPUS=($1); N=${#GPUS[@]}; SEEDS=${2:-"0 1 2"}
M3=weights_base/Qwen2.5-VL-3B-Instruct
F=feats/lora3b_drivelm_v; R=results/lora3b_vsr/drivelm
FQ=feats/lora3b_drivelm_q
# view-isolated readings (qv) and the standard question states (q, frames) are stored by two extraction runs
for MODE in v q; do
  if [ $MODE = v ]; then O=$F; X="--view_states 21,24,27,30,33 --view_rows 128"; [ "$(ls $F/qv 2>/dev/null | wc -l)" -gt 0 ] && continue; else O=$FQ; X=""; fi
  for i in $(seq 0 $((N-1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup python -u src/extract.py --model $M3 --lora weights_lora/lora3b_drivelm --frames data_proc/nus_frames.jsonl --questions data_proc/drivelm_train.jsonl data_proc/drivelm_val.jsonl data_proc/drivelm_test.jsonl --vocab drivelm:data_proc/drivelm_vocab.json --img_root data/img --out $O --vis_layers mid $X --shard $i --nshards $N > logs/extract_lora3b_drivelm_${MODE}_$i.log 2>&1 &
  done
  wait
done
echo "EXTRACT_DONE $(ls $FQ/q | wc -l) $(du -sh $F $FQ | cut -f1 | tr '\n' ' ')"
G=${GPUS[0]}
for s in $SEEDS; do for h in VSR_POOL STACKC; do
  CUDA_VISIBLE_DEVICES=$G python -u src/train_head.py --feat $FQ --qv_feat $F --data data_proc --ds drivelm --head $h --seed $s --out $R > logs/head_lora3b_vsr_${h}_s$s.log 2>&1
done; done
python src/aggregate.py $R data_proc --ref VSR_POOL > results/seedslora3b_vsr_drivelm.txt 2>&1
CUDA_VISIBLE_DEVICES=$G python -u src/eval_head.py --runs $R/drivelm_VSR_POOL_s0 --feat $FQ --qv_feat $F --data data_proc --out results/attrib_lora --attrib > logs/attrib_lora.log 2>&1
python src/attrib_eval.py data_proc results/attrib_lora.json results/attrib_lora/drivelm_VSR_POOL_s0 >> logs/attrib_lora.log 2>&1
echo "LORA_VSR_DONE $(date)"
