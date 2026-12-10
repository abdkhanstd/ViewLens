"""Download MAPLM-QA v2 images for the val and test splits and a fixed random subset of train frames."""
import json, os, random, sys
from huggingface_hub import snapshot_download
root = sys.argv[1]; n_train = int(sys.argv[2])
ids = []
for s in ["val", "test"]:
    ids += list(json.load(open(f"{root}/maplm/data/{s}_v2.json")).keys())
tr = sorted(json.load(open(f"{root}/maplm/data/train_v2.json")).keys())
random.Random(0).shuffle(tr)
ids += tr[:n_train]
json.dump(tr[:n_train], open(f"{root}/maplm/train_subset_ids.json", "w"))
pats = [f"data/images/{i}/*" for i in ids]
print("frames", len(ids), flush=True)
for k in range(0, len(pats), 1000):
    snapshot_download("LLVM-AD/maplm_v2", repo_type="dataset", local_dir=f"{root}/maplm", allow_patterns=pats[k:k+1000], max_workers=16)
    print("done", k + 1000, flush=True)
