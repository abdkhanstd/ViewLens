#!/bin/bash
# Fresh server setup (China network): Python venv from the Tsinghua mirror, models and data from hf-mirror.
# usage: bash scripts/setup_server.sh <python_bin>
set -e
cd ~/dv
PY=${1:-python3}
mkdir -p logs feats results weights_base data/dl/drivelm data/dl/maplm data/img tmp
export TMPDIR=$HOME/dv/tmp  # the root partition may be full; keep pip and Python temporaries on /home
M=https://hf-mirror.com
L=$HOME/dv/tmp/dv_dl.txt; : > $L
add() { echo "$1" >> $L; echo "  dir=$2" >> $L; echo "  out=$3" >> $L; }
for m in "Qwen2.5-VL-3B-Instruct 2" "Qwen2.5-VL-7B-Instruct 5"; do
  set -- $m; name=$1; n=$2; d=$HOME/dv/weights_base/$name
  for f in config.json chat_template.json generation_config.json merges.txt model.safetensors.index.json preprocessor_config.json tokenizer_config.json tokenizer.json vocab.json; do
    add "$M/Qwen/$name/resolve/main/$f" $d $f
  done
  for i in $(seq 1 $n); do f=$(printf "model-%05d-of-%05d.safetensors" $i $n); add "$M/Qwen/$name/resolve/main/$f" $d $f; done
done
for f in drivelm_nus_imgs_train.zip drivelm_nus_imgs_val.zip; do add "$M/datasets/data-loader/DriveLM_raw_data/resolve/main/$f" $HOME/dv/data/dl/drivelm $f; done
for f in maplm_v0.1.z01 maplm_v0.1.z02 maplm_v0.1.z03 maplm_v0.1.zip; do add "$M/datasets/data-loader/MapLM_raw_data/resolve/main/$f" $HOME/dv/data/dl/maplm $f; done
if pgrep -f "aria2c -i .*dv_dl.txt" > /dev/null; then
  ARIA=""  # a download from an earlier attempt is still running
else
  aria2c -i $L -x16 -s16 -j6 -c --auto-file-renaming=false --console-log-level=warn --summary-interval=120 > logs/aria_setup.log 2>&1 &
  ARIA=$!
fi
[ -x venv/bin/python ] || $PY -m venv venv
PIP="venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --resume-retries 50"
for attempt in 1 2 3; do
  venv/bin/python -c "import torch, torchvision, transformers, peft, scipy, matplotlib" 2>/dev/null && break
  venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple -U pip
  $PIP torch==2.5.1 torchvision==0.20.1 transformers==4.57.1 peft accelerate numpy scipy pillow safetensors matplotlib || true
done
echo "venv ok: $(venv/bin/python -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())')"
if [ -n "$ARIA" ]; then wait $ARIA; else while pgrep -f "aria2c -i .*dv_dl.txt" > /dev/null; do sleep 30; done; fi
echo DOWNLOADS_DONE
venv/bin/python src/prep_images.py data/dl/drivelm/drivelm_nus_imgs_val.zip data/dl/drivelm/drivelm_nus_imgs_train.zip --out data/img
echo "nus images $(find data/img/nuscenes -name '*.jpg' | wc -l)"
D=data/dl/maplm
zip -q -s 0 $D/maplm_v0.1.zip --out $D/maplm_full.zip && rm -f $D/maplm_v0.1.z0? $D/maplm_v0.1.zip
venv/bin/python src/prep_images.py $D/maplm_full.zip --out data/img --maplm --ids data_proc/maplm_keep_ids.json
echo "maplm images $(find data/img/maplm -name '*.jpg' | wc -l)"
rm -f $D/maplm_full.zip
echo SETUP_DONE
