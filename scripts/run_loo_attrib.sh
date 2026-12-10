#!/bin/bash
# Leave-one-camera-out attribution through the attention masks for readouts of the merged question state (DriveLM
# test frames, seed-0 heads). For each camera slot k the question is read once more with slot k hidden (the flagged
# reading of extract.py --dead); the attribution of a question is the slot whose hiding lowers the log-probability of
# the predicted answer the most. Run on the original images and on the permuted images (run_perm_attrib.sh).
# usage: bash scripts/run_loo_attrib.sh "<gpu list, one extraction shard per entry>"
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
GPUS=($1)
N=${#GPUS[@]}
M3=weights_base/Qwen2.5-VL-3B-Instruct
R=results/q3b_nus/drivelm
# two evaluation groups, because one call needs a common question layer
RUNS_A="$R/drivelm_STACKC_s0 $R/drivelm_VSR_POOL_s0"
RUNS_B="$R/drivelm_PROBE_MLP_Q27_s0 $R/drivelm_FLAT_Q27_s0"
mkdir -p data_proc/loo results/loo
python - <<PY
import json
test = {json.loads(l)["frame"] for l in open("data_proc/drivelm_test.jsonl")}
fr = [json.loads(l) for l in open("data_proc/nus_frames.jsonl")]
fr = [f for f in fr if f["frame"] in test]
for k in range(6):
    json.dump({f["frame"]: [f["views"][k][0]] for f in fr}, open(f"data_proc/loo/dead_{k}.json", "w"))
print(len(fr), "frames")
PY
for src in orig perm; do
  [ $src = orig ] && IMG=data/img || IMG=data/img_perm/perm
  for k in 0 1 2 3 4 5; do
    [ -f results/loo/.done_${src}_$k ] && continue
    until [ $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) -ge 15 ]; do echo "waiting for disk space $(date)"; sleep 600; done
    OUT=feats/loo_${src}_$k
    for i in $(seq 0 $((N-1))); do
      CUDA_VISIBLE_DEVICES=${GPUS[$i]} python -u src/extract.py --model $M3 --frames data_proc/nus_frames.jsonl --questions data_proc/drivelm_test.jsonl \
        --vocab drivelm:data_proc/drivelm_vocab.json --img_root $IMG --out $OUT --vis_layers mid --view_states 21,24,27,30,33 \
        --view_rows 128 --both --no_text --gen_splits none --dead data_proc/loo/dead_$k.json \
        --shard $i --nshards $N > logs/extract_loo_${src}_${k}_$i.log 2>&1 &
    done
    wait
    for g in A B; do
      RUNS=RUNS_$g
      CUDA_VISIBLE_DEVICES=${GPUS[0]} python src/eval_head.py --runs ${!RUNS} --feat $OUT --data data_proc --out results/loo/${src}_k$k \
        --dead data_proc/loo/dead_$k.json --flag_query > logs/loo_eval_${src}_${k}_$g.log 2>&1
    done
    ok=1; grep -q Traceback logs/extract_loo_${src}_${k}_*.log logs/loo_eval_${src}_${k}_*.log && ok=0
    [ $ok = 1 ] && touch results/loo/.done_${src}_$k
    rm -rf $OUT
    echo "LOO_DONE $src $k ok=$ok $(date)"
  done
done
python src/loo_attrib.py data_proc data/img_perm/perm/perm.json results/loo results/attrib results/loo_attrib.json > logs/loo_attrib.log 2>&1
echo LOO_ALL_DONE
