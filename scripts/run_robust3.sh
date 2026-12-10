#!/bin/bash
# Robustness study, second pass (revision): adds the layer-27 baselines (MLP probe and token attention with a layer-27
# query), two more severities of fog, darkness and blur, and a second camera-failure mode (foreign1: one camera shows
# the same camera of another scene). Already evaluated (type, run) pairs are skipped by eval_head.py.
# Camera failures are evaluated unflagged and flagged. In the flagged variant every readout that reads a question state at
# a stored view-state layer reads it without the failed views (--flag_query).
# usage: bash scripts/run_robust3.sh "<gpu list, one extraction shard per entry>" "<types>"
cd ~/dv
source venv/bin/activate
export OMP_NUM_THREADS=6 TMPDIR=$HOME/tmp
mkdir -p $TMPDIR logs results/robust
GPUS=($1); TYPES=$2
M3=weights_base/Qwen2.5-VL-3B-Instruct
VL=21,24,27,30,33
HEADS_A="VSR_POOL VSR_POOL_DV STACKC STACK FLAT PROBE_MLP"
HEADS_B="PROBE_MLP_Q27 FLAT_Q27"
TAG=_R3
python - <<PY
import json
for d in ["nuscenes_qa", "drivelm", "maplm"]:
    json.dump(sorted({json.loads(l)["frame"] for l in open(f"data_proc/{d}_test.jsonl")}), open(f"data_proc/test_frames_{d}.json", "w"))
PY
# one dataset at a time keeps the temporary features small (the shared disk is nearly full)
for t in $TYPES; do
  for d in nuscenes_qa drivelm maplm; do
    if [ $d = maplm ]; then G=maplm; FD=q3b_maplm; else G=nus; FD=q3b_nus; fi
    [ -f results/robust/.done${TAG}_${t}_$d ] && continue
    until [ $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) -ge 15 ]; do echo "waiting for disk space $(date)"; sleep 600; done
    FR=data_proc/${G}_frames.jsonl
    python src/corrupt.py $FR data/img data/img_c${TAG}_$d data_proc/test_frames_$d.json $t
    OUT=feats/c${TAG}_${t}_$d
    DEAD=""; [[ $t == crash* || $t == foreign* ]] && DEAD="data/img_c${TAG}_$d/$t/dead_views.json"
    N=${#GPUS[@]}
    for i in $(seq 0 $((N-1))); do
      CUDA_VISIBLE_DEVICES=${GPUS[$i]} python -u src/extract.py --model $M3 --frames $FR --questions data_proc/${d}_test.jsonl --vocab $d:data_proc/${d}_vocab.json         --img_root data/img_c${TAG}_$d/$t --out $OUT --vis_layers mid --view_states $VL --view_rows 128 --both --no_text --gen_splits none ${DEAD:+--dead $DEAD}         --shard $i --nshards $N > logs/extract_c${TAG}_${t}_${d}_$i.log 2>&1 &
    done
    wait
    i=0
    for grp in A B; do
      H=HEADS_$grp
      RUNS=$(for h in ${!H}; do for s in 0 1 2 3 4; do for R in results/$FD/$d/${d}_${h}_s$s results/abl/$d/${d}_${h}_s$s; do [ -f $R/metrics.json ] && echo $R; done; done; done)
      [ -z "$RUNS" ] && continue
      CUDA_VISIBLE_DEVICES=${GPUS[$i]} python src/eval_head.py --runs $RUNS --feat $OUT --data data_proc --out results/robust/$t ${DEAD:+--dead $DEAD --flag_query}         > logs/robust_eval${TAG}_${t}_${d}_$grp.log 2>&1 &
      i=$((i+1))
    done
    wait
    ok=1; for grp in A B; do grep -q Traceback logs/robust_eval${TAG}_${t}_${d}_$grp.log 2>/dev/null && ok=0; done
    [ $ok = 1 ] && touch results/robust/.done${TAG}_${t}_$d
    rm -rf $OUT data/img_c${TAG}_$d/$t
    echo "ROBUST${TAG}_DONE $t $d ok=$ok $(date)"
  done
done
echo ROBUST${TAG}_ALL_DONE
