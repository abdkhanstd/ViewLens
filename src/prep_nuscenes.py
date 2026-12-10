"""Build the NuScenes-QA and DriveLM-nuScenes question files used in the study.

Frames: the 4,072 DriveLM training keyframes (696 nuScenes training scenes) and the 799 DriveLM
validation keyframes (149 nuScenes validation scenes). The 696 training scenes are split by scene
into train / val / test (70 / 10 / 20, seed 0).

NuScenes-QA: training questions on S_train, model selection on S_val, and the official NuScenes-QA
validation questions of the 799 held-out keyframes as the test set.
DriveLM: closed-form questions (yes/no perception, prediction and planning questions, plus the ego
behaviour split into a steering and a speed question) on S_train / S_val / S_test.
"""
import json, os, random, re, sys, collections

RAW = sys.argv[1]          # raw data folder
OUT = sys.argv[2]          # output folder for the processed jsonl files
os.makedirs(OUT, exist_ok=True)
CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]

tr = json.load(open(f"{RAW}/drivelm/v1_1_train_nus.json"))
va = json.load(open(f"{RAW}/drivelm/v1_1_val_nus_q_only.json"))

def frame_views(f):
    return [[c, "nuscenes/" + f["image_paths"][c].split("nuscenes/")[-1]] for c in CAMS]

scenes = sorted(tr.keys())
random.Random(0).shuffle(scenes)
n = len(scenes)
split_of_scene = {}
for i, s in enumerate(scenes):
    split_of_scene[s] = "train" if i < int(0.7 * n) else ("val" if i < int(0.8 * n) else "test")

frames = {}
for s, sc in tr.items():
    for tok, f in sc["key_frames"].items():
        frames[tok] = {"frame": tok, "scene": s, "split": split_of_scene[s], "views": frame_views(f)}
for s, sc in va.items():
    for tok, f in sc["key_frames"].items():
        frames[tok] = {"frame": tok, "scene": s, "split": "heldout", "views": frame_views(f)}

# ---------------- NuScenes-QA ----------------
NSQA_SUFFIX = "Answer the question using a single word or number."
nsqa = {"train": [], "val": [], "test": []}
for sp in ["train", "val"]:
    for i, q in enumerate(json.load(open(f"{RAW}/nuscenes_qa/questions/NuScenes_{sp}_questions.json"))["questions"]):
        fr = frames.get(q["sample_token"])
        if fr is None:
            continue
        if sp == "val":
            if fr["split"] != "heldout":
                continue
            out = "test"
        else:
            if fr["split"] not in ("train", "val"):
                continue
            out = fr["split"]
        nsqa[out].append({"qid": f"nsqa_{sp}_{i}", "frame": fr["frame"], "question": q["question"], "suffix": NSQA_SUFFIX,
                          "answer": q["answer"], "type": q["template_type"], "hop": q["num_hop"]})

# ---------------- DriveLM (closed form) ----------------
YN_SUFFIX = "Answer yes or no."
STEER = ["going straight", "slightly steering to the left", "slightly steering to the right", "steering to the left", "steering to the right", "turning left", "turning right"]
def norm_behaviour(a):
    parts = [p.strip().lower() for p in re.split(r"\.\s*", a) if p.strip()]
    steer = speed = None
    for p in parts:
        p = p.replace("the ego vehicle is ", "")
        if any(p.startswith(s) for s in STEER) and steer is None:
            steer = p
        elif speed is None:
            speed = p
    return steer, speed

STEER_OPTS = ["going straight", "slightly steering to the left", "slightly steering to the right", "steering to the left", "steering to the right"]
SPEED_OPTS = ["not moving", "driving slowly", "driving with normal speed", "driving fast", "driving very fast"]
LETTERS = "ABCDEFGH"
def mcq_suffix(opts):
    return "Options: " + " ".join(f"{LETTERS[i]}. {o}." for i, o in enumerate(opts)) + " Answer with the option letter."

dlm = {"train": [], "val": [], "test": []}
for s, sc in tr.items():
    sp = split_of_scene[s]
    for tok, f in sc["key_frames"].items():
        for task in ["perception", "prediction", "planning"]:
            for j, x in enumerate(f["QA"].get(task, [])):
                a = str(x["A"]).strip()
                m = re.match(r"^(yes|no)\b", a.lower())
                if not m:
                    continue
                dlm[sp].append({"qid": f"dlm_{tok}_{task}_{j}", "frame": tok, "question": x["Q"].strip(), "suffix": YN_SUFFIX,
                                "answer": m.group(1), "type": f"{task}_yn"})
        for j, x in enumerate(f["QA"].get("behavior", [])):
            steer, speed = norm_behaviour(str(x["A"]))
            if steer and steer not in STEER_OPTS:
                steer = None
            if speed and speed not in SPEED_OPTS:
                speed = None
            if steer:
                dlm[sp].append({"qid": f"dlm_{tok}_steer_{j}", "frame": tok, "question": "Predict the steering behavior of the ego vehicle.",
                                "suffix": mcq_suffix(STEER_OPTS), "options": STEER_OPTS, "answer": steer, "type": "behavior_steer"})
            if speed:
                dlm[sp].append({"qid": f"dlm_{tok}_speed_{j}", "frame": tok, "question": "Predict the speed behavior of the ego vehicle.",
                                "suffix": mcq_suffix(SPEED_OPTS), "options": SPEED_OPTS, "answer": speed, "type": "behavior_speed"})

# answers that occur fewer than 20 times in training are rare free-text variants; drop them everywhere
for name, d in [("nuscenes_qa", nsqa), ("drivelm", dlm)]:
    cnt = collections.Counter(r["answer"] for r in d["train"])
    keep = {a for a, c in cnt.items() if c >= 20}
    vocab = sorted(keep)
    for sp in d:
        before = len(d[sp])
        d[sp] = [r for r in d[sp] if r["answer"] in keep]
        print(name, sp, "questions", len(d[sp]), "dropped", before - len(d[sp]), "frames", len({r["frame"] for r in d[sp]}))
        with open(f"{OUT}/{name}_{sp}.jsonl", "w") as fo:
            for r in d[sp]:
                fo.write(json.dumps(r) + "\n")
    json.dump(vocab, open(f"{OUT}/{name}_vocab.json", "w"))
    print(name, "vocab", len(vocab), vocab[:40])
    print(name, "types", collections.Counter(r["type"] for r in d["test"]).most_common())

with open(f"{OUT}/nus_frames.jsonl", "w") as fo:
    for fr in frames.values():
        fo.write(json.dumps(fr) + "\n")
print("frames", collections.Counter(fr["split"] for fr in frames.values()))
