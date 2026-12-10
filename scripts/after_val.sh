#!/bin/bash
# Wait for the DriveLM validation images, resize them, then run the extraction self-test on 3 frames.
cd ~/dv
source venv/bin/activate
while [ -f data/dl/drivelm/drivelm_nus_imgs_val.zip.aria2 ]; do sleep 20; done
python src/prep_images.py data/dl/drivelm/drivelm_nus_imgs_val.zip --out data/img
echo "images $(find data/img/nuscenes -name '*.jpg' | wc -l)"
CUDA_VISIBLE_DEVICES=0 python -u src/extract.py --model weights_base/Qwen2.5-VL-3B-Instruct --frames data_proc/nus_frames.jsonl \
  --questions data_proc/nuscenes_qa_test.jsonl data_proc/drivelm_test.jsonl \
  --vocab nuscenes_qa:data_proc/nuscenes_qa_vocab.json drivelm:data_proc/drivelm_vocab.json \
  --img_root data/img --out feats/selftest --selftest --limit 3
echo SELFTEST_EXIT $?
