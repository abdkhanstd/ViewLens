#!/bin/bash
# Robustness study on the test splits: corrupted images -> features (view-isolated and standard question states,
# middle-layer visual tokens) -> evaluate every trained 3B head (5 seeds) -> delete the corrupted features.
# Camera-failure types are evaluated twice: unflagged, and flagged (failed views removed with the attention mask).
# usage: bash scripts/run_robust.sh "<gpu list for extraction shards>" "<types>"
# optional env: HEADS (heads to evaluate), TAG (done-marker and log tag, default empty), WAIT_DV=1 (wait for the view-dropout heads)
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
mkdir -p $TMPDIR logs results/robust
GPUS=($1); TYPES=$2
M3=weights_base/Qwen2.5-VL-3B-Instruct
VL=21,24,27,30,33
HEADS=${HEADS:-"VSR_POOL VSR VSR_POOL_NONULL STACKC STACK FLAT VFR PROBE_MLP PROBE_LIN"}
TAG=${TAG:-}
[ "$WAIT_DV" = 1 ] && until [ "$(grep -c MULTI_DONE logs/multi_dv.out 2>/dev/null)" -ge 3 ]; do sleep 300; done
python - <<EOF
import json
def fr(ps): return sorted({json.loads(l)["frame"] for p in ps for l in open(p)})
json.dump(fr(["data_proc/nuscenes_qa_test.jsonl", "data_proc/drivelm_test.jsonl"]), open("data_proc/test_frames_nus.json", "w"))
json.dump(fr(["data_proc/maplm_test.jsonl"]), open("data_proc/test_frames_maplm.json", "w"))
EOF
for t in $TYPES; do
  for G in nus maplm; do
    if [ $G = nus ]; then DS="nuscenes_qa drivelm"; FD=q3b_nus; else DS="maplm"; FD=q3b_maplm; fi
    [ -f results/robust/.done${TAG}_${t}_$G ] && continue
    FR=data_proc/${G}_frames.jsonl
    python src/corrupt.py $FR data/img data/img_c${TAG}_$G data_proc/test_frames_$G.json $t
    OUT=feats/c${TAG}_${t}_$G
    QS=""; VOC=""
    for d in $DS; do QS="$QS data_proc/${d}_test.jsonl"; VOC="$VOC $d:data_proc/${d}_vocab.json"; done
    DEAD=""; [[ $t == crash* ]] && DEAD="data/img_c${TAG}_$G/$t/dead_views.json"
    N=${#GPUS[@]}
    for i in $(seq 0 $((N-1))); do
      CUDA_VISIBLE_DEVICES=${GPUS[$i]} python -u src/extract.py --model $M3 --frames $FR --questions $QS --vocab $VOC --img_root data/img_c${TAG}_$G/$t \
        --out $OUT --vis_layers mid --view_states $VL --view_rows 128 --both --no_text --gen_splits none ${DEAD:+--dead $DEAD} \
        --shard $i --nshards $N > logs/extract_c${TAG}_${t}_${G}_$i.log 2>&1 &
    done
    wait
    i=0
    for d in $DS; do
      RUNS=$(for h in $HEADS; do for s in 0 1 2 3 4; do for R in results/$FD/$d/${d}_${h}_s$s results/abl/$d/${d}_${h}_s$s; do [ -f $R/metrics.json ] && echo $R; done; done; done)
      CUDA_VISIBLE_DEVICES=${GPUS[$i]} python src/eval_head.py --runs $RUNS --feat $OUT --data data_proc --out results/robust/$t ${DEAD:+--dead $DEAD}         > logs/robust_eval${TAG}_${t}_$d.log 2>&1 &
      i=$((i+2))
    done
    wait
    ok=1; for d in $DS; do grep -q Traceback logs/robust_eval${TAG}_${t}_$d.log && ok=0; done
    [ $ok = 1 ] && touch results/robust/.done${TAG}_${t}_$G && rm -rf $OUT data/img_c${TAG}_$G/$t
    echo "ROBUST${TAG}_DONE $t $G $(date)"
  done
done
echo ROBUST${TAG}_ALL_DONE
