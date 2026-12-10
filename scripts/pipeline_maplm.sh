#!/bin/bash
# MAPLM: wait for the v0.1 split archive, merge it, resize the images of the used frames, build the question files.
cd ~/dv
source venv/bin/activate
D=data/dl/maplm
while ls $D/*.aria2 >/dev/null 2>&1 || [ ! -f $D/maplm_v0.1.zip ]; do sleep 30; done
[ -f $D/maplm_full.zip ] || zip -q -s 0 $D/maplm_v0.1.zip --out $D/maplm_full.zip
python src/prep_images.py $D/maplm_full.zip --out data/img --maplm --ids data/maplm/maplm_keep_ids.json
echo "maplm images $(find data/img/maplm -name '*.jpg' | wc -l)"
python src/prep_maplm.py data data_proc data/img
echo MAPLM_READY
