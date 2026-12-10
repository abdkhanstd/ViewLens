#!/bin/bash
# After the first robustness pass: camera-failure re-test with the view-dropout heads and the 7B backbone, side by side
# on GPUs 3-7 (one extraction shard of each per GPU).
cd ~/dv
until grep -q ROBUST_ALL_DONE logs/robust.log; do sleep 300; done
TAG=_DV WAIT_DV=1 HEADS="VSR_POOL_DV VSR_POOL STACKC FLAT" bash scripts/run_robust2.sh "3 4 5 6 7" "crash1 crash2" > logs/robust_dv.log 2>&1 &
bash scripts/run_7b.sh "3 4 5 6 7" > logs/run7b.log 2>&1
wait
