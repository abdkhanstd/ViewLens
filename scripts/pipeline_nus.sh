#!/bin/bash
# nuScenes datasets: wait for the DriveLM train images, resize, extract 3B features on two GPUs, run the seed-0 pilot.
cd ~/dv
source venv/bin/activate
D=data/dl/drivelm
while [ -f $D/drivelm_nus_imgs_train.zip.aria2 ]; do sleep 30; done
python src/prep_images.py $D/drivelm_nus_imgs_train.zip --out data/img
echo "images $(find data/img/nuscenes -name '*.jpg' | wc -l)"
bash scripts/run_nus_extract.sh weights_base/Qwen2.5-VL-3B-Instruct feats/q3b_nus "0 1"
echo EXTRACT_DONE
bash scripts/run_heads.sh feats/q3b_nus nuscenes_qa 0 "0" &
bash scripts/run_heads.sh feats/q3b_nus drivelm 1 "0" &
wait
python src/aggregate.py results/q3b_nus/nuscenes_qa data_proc --ref VFR
python src/aggregate.py results/q3b_nus/drivelm data_proc --ref VFR
echo PILOT_DONE
