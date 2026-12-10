#!/bin/bash
# Attribution check with permuted camera images (DriveLM test frames): permute the images over the camera slots,
# extract the states, compute the leave-one-view-out attributions of the seed-0 heads, compare label and content slots.
# usage: bash scripts/run_perm_attrib.sh "<gpu list, one extraction shard per entry>"
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
GPUS=($1)
M3=weights_base/Qwen2.5-VL-3B-Instruct
python - <<PY
import json
json.dump(sorted({json.loads(l)["frame"] for l in open("data_proc/drivelm_test.jsonl")}), open("data_proc/test_frames_drivelm.json", "w"))
PY
python src/corrupt.py data_proc/nus_frames.jsonl data/img data/img_perm data_proc/test_frames_drivelm.json perm
OUT=feats/perm_drivelm
N=${#GPUS[@]}
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python -u src/extract.py --model $M3 --frames data_proc/nus_frames.jsonl --questions data_proc/drivelm_test.jsonl \
    --vocab drivelm:data_proc/drivelm_vocab.json --img_root data/img_perm/perm --out $OUT --vis_layers mid --view_states 21,24,27,30,33 \
    --view_rows 128 --both --no_text --gen_splits none --shard $i --nshards $N > logs/extract_perm_$i.log 2>&1 &
done
wait
R=results/q3b_nus/drivelm
CUDA_VISIBLE_DEVICES=${GPUS[0]} python src/eval_head.py --runs $R/drivelm_VSR_POOL_s0 $R/drivelm_VSR_s0 $R/drivelm_FLAT_s0 --feat $OUT --data data_proc \
  --out results/attrib_perm --attrib > logs/attrib_perm.log 2>&1
python src/attrib_perm.py data_proc data/img_perm/perm/perm.json results/attrib results/attrib_perm results/attrib_perm.json \
  drivelm_VSR_POOL_s0 drivelm_VSR_s0 drivelm_FLAT_s0 >> logs/attrib_perm.log 2>&1
grep -q Traceback logs/attrib_perm.log || rm -rf $OUT
echo PERM_DONE
