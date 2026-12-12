#!/bin/bash
# ViewLens on the LoRA-adapted backbone: view-isolated readings and standard question states of the merged LoRA
# model for one benchmark, then the ViewLens head and the depth stack with the prior contrast on these readings.
# On DriveLM the camera attribution check is run as well. The stored features are removed at the end.
# usage: bash scripts/run_lora_vsr.sh <ds> "<gpu list, one extraction shard per entry>" "<seeds>"
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
DS=$1; GPUS=($2); N=${#GPUS[@]}; SEEDS=${3:-"0 1 2"}
M3=weights_base/Qwen2.5-VL-3B-Instruct
if [ $DS = maplm ]; then FR=data_proc/maplm_frames.jsonl; else FR=data_proc/nus_frames.jsonl; fi
F=feats/lora3b_${DS}_v; FQ=feats/lora3b_${DS}_q; R=results/lora3b_vsr/$DS
# the heads used here do not read the stored image tokens, so these files are pruned while the extraction runs,
# and the run stops itself if the shared disk gets short
( while sleep 120; do find $FQ/frames -name "*.pt" -mmin +2 -delete 2>/dev/null
  a=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); if [ $a -lt 18 ]; then echo "DISK_GUARD_STOP $DS $a"; pkill -u $USER -f "lora3b_${DS}_[vq]"; kill $$; fi; done ) &
GUARD=$!
for MODE in v q; do
  if [ $MODE = v ]; then O=$F; X="--view_states 21,24,27,30,33 --view_rows 128"; else O=$FQ; X=""; fi
  for i in $(seq 0 $((N-1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup python -u src/extract.py --model $M3 --lora weights_lora/lora3b_$DS --frames $FR --questions data_proc/${DS}_train.jsonl data_proc/${DS}_val.jsonl data_proc/${DS}_test.jsonl --vocab $DS:data_proc/${DS}_vocab.json --img_root data/img --out $O --vis_layers mid $X --shard $i --nshards $N > logs/extract_lora3b_${DS}_${MODE}_$i.log 2>&1 &
    PIDS="$PIDS $!"
  done
  wait $PIDS; PIDS=""
done
echo "EXTRACT_DONE $DS $(ls $FQ/q | wc -l) $(du -sh $F $FQ | cut -f1 | tr '\n' ' ')"
G=${GPUS[0]}
for s in $SEEDS; do for h in VSR_POOL STACKC; do
  CUDA_VISIBLE_DEVICES=$G python -u src/train_head.py --feat $FQ --qv_feat $F --data data_proc --ds $DS --head $h --seed $s --out $R > logs/head_lora3b_vsr_${DS}_${h}_s$s.log 2>&1
done; done
python src/aggregate.py $R data_proc --ref VSR_POOL > results/seedslora3b_vsr_$DS.txt 2>&1
if [ $DS = drivelm ]; then
  CUDA_VISIBLE_DEVICES=$G python -u src/eval_head.py --runs $R/drivelm_VSR_POOL_s0 --feat $FQ --qv_feat $F --data data_proc --out results/attrib_lora --attrib > logs/attrib_lora.log 2>&1
  python src/attrib_eval.py data_proc results/attrib_lora.json results/attrib_lora/drivelm_VSR_POOL_s0 >> logs/attrib_lora.log 2>&1
fi
kill $GUARD 2>/dev/null
[ -s results/seedslora3b_vsr_$DS.txt ] && grep -q "VSR_POOL" results/seedslora3b_vsr_$DS.txt && rm -rf $F $FQ
echo "LORA_VSR_DONE $DS $(date)"
