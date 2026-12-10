#!/bin/bash
# One-frame check of a model family before a full run: the cached two-stage pass must match one full forward pass,
# and the stored states must have one image-token run per camera.
# usage: bash scripts/selftest_family.sh <model_dir> <gpu> <view_layers> <q_every> <view_rows>
cd ~/dv
source venv/bin/activate
M=$1; G=$2; VL=$3; QE=$4; VR=$5
T=tmp/selftest_$(basename $M)_$(date +%s)
mkdir -p $T
CUDA_VISIBLE_DEVICES=$G python -u src/extract.py --model $M --frames data_proc/nus_frames.jsonl --questions data_proc/drivelm_test.jsonl \
  --vocab drivelm:data_proc/drivelm_vocab.json --img_root data/img --out $T --vis_layers mid --view_states $VL --view_rows $VR \
  --both --no_vis --no_text --q_every $QE --limit 2 --selftest 2>&1 | grep -v "Warning\|warn(" | tail -6
python - $T <<'EOF'
import sys, glob, torch
f = sorted(glob.glob(sys.argv[1] + "/q/*.pt"))[0]
d = torch.load(f, weights_only=False)
e = torch.load(f.replace("/q/", "/qv/"), weights_only=False)
print("qlast", tuple(d["qlast"].shape), "states", tuple(e["states"].shape), "gen", d["gen"][:4])
print("peak GPU memory (GB): see nvidia-smi during the run")
EOF
