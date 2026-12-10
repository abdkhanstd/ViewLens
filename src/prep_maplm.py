"""Build the MAPLM-QA (v2) closed-form question files.

Views per frame: front, back-left and back-right camera photographs and the LiDAR bird's-eye-view image.
Closed-form tasks: scene type (SCN), point-cloud quality (QLT), intersection type (INT), lane count (LAN)
and ego speed behaviour (SPEED). Official val and test splits; a fixed random subset of the official train
split is used for training (ids in train_subset_ids.json).
"""
import json, os, sys, collections

RAW, OUT = sys.argv[1], sys.argv[2]
IMG = sys.argv[3] if len(sys.argv) > 3 else None  # resized image root holding maplm/{frame}/{file}; frames without images are skipped
os.makedirs(OUT, exist_ok=True)
LETTERS = "ABCDEFGH"
VIEWS = [("FRONT", "photo_forward.jpg"), ("BACK_LEFT", "photo_lef_back.jpg"), ("BACK_RIGHT", "photo_rig_back.jpg"), ("BEV", "point_cloud_bev.jpg")]
TASKS = {"SCN": "perception", "QLT": "perception", "INT": "perception", "LAN": "perception", "SPEED": "behavior"}

def mcq_suffix(opts):
    return "Options: " + " ".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts)) + " Answer with the option letter."

sub = set(json.load(open(f"{RAW}/maplm/train_subset_ids.json")))
frames = []
vocab_counter = collections.Counter()
recs = {}
for sp in ["train", "val", "test"]:
    d = json.load(open(f"{RAW}/maplm/data/{sp}_v2.json"))
    recs[sp] = []
    for fid, x in d.items():
        if sp == "train" and fid not in sub:
            continue
        views = [[v, f"maplm/{fid}/{fn}"] for v, fn in VIEWS]
        if IMG and not all(os.path.exists(f"{IMG}/{p}") for _, p in views):
            continue
        frames.append({"frame": fid, "scene": fid, "split": sp, "views": views})
        for tag, grp in TASKS.items():
            q = x["QA"][grp].get(tag)
            if q is None:
                continue
            ans = q["answer"]
            if isinstance(ans, list):
                if len(ans) != 1:
                    continue
                ans = ans[0]
            ans = str(ans).strip()
            r = {"qid": f"maplm_{fid}_{tag}", "frame": fid, "question": q["question"].strip(), "answer": ans, "type": tag}
            if q["option"]:
                if ans not in q["option"]:
                    continue
                r["options"] = q["option"]
                r["suffix"] = mcq_suffix(q["option"])
            else:
                r["suffix"] = "Answer with a single number."
            recs[sp].append(r)

cnt = collections.Counter(r["answer"] for r in recs["train"])
keep = {a for a, c in cnt.items() if c >= 5}
for sp in recs:
    before = len(recs[sp])
    recs[sp] = [r for r in recs[sp] if r["answer"] in keep]
    print("maplm", sp, len(recs[sp]), "dropped", before - len(recs[sp]), "frames", len({r["frame"] for r in recs[sp]}),
          collections.Counter(r["type"] for r in recs[sp]).most_common())
    with open(f"{OUT}/maplm_{sp}.jsonl", "w") as fo:
        for r in recs[sp]:
            fo.write(json.dumps(r) + "\n")
json.dump(sorted(keep), open(f"{OUT}/maplm_vocab.json", "w"))
print("vocab", len(keep))
with open(f"{OUT}/maplm_frames.jsonl", "w") as fo:
    for fr in frames:
        fo.write(json.dumps(fr) + "\n")
