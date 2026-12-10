"""Camera attribution check on DriveLM questions that name a direction relative to the ego car
("... to the back left of the ego car?"). The named direction defines the camera that holds the evidence.
For each head, hit@1 = share of such questions whose highest leave-one-view-out score (pred.npz 'occ' from
eval_head.py --attrib) falls on the named camera. Chance is 1/6.
usage: python attrib_eval.py <data_dir> <out.json> <run_out_dir> [<run_out_dir> ...]"""
import sys, json, re, os
import numpy as np

data, out, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
DIR = {"front left": "CAM_FRONT_LEFT", "front right": "CAM_FRONT_RIGHT", "back left": "CAM_BACK_LEFT",
       "back right": "CAM_BACK_RIGHT", "front": "CAM_FRONT", "back": "CAM_BACK"}
pat = re.compile(r"to the (front left|front right|back left|back right|front|back) of the ego")
frames = {json.loads(l)["frame"]: [v[0] for v in json.loads(l)["views"]] for l in open(os.path.join(data, "nus_frames.jsonl"))}
target, ans, typ = {}, {}, {}
for l in open(os.path.join(data, "drivelm_test.jsonl")):
    r = json.loads(l)
    m = pat.search(r["question"])
    if m:
        target[r["qid"]] = frames[r["frame"]].index(DIR[m.group(1)])
        ans[r["qid"]], typ[r["qid"]] = r["answer"], r["type"]
res = {"n_questions": len(target), "chance": 1 / 6}
for rd in runs:
    z = np.load(os.path.join(rd, "pred.npz"), allow_pickle=True)
    qid, occ = [str(q) for q in z["qid"]], z["occ"]
    pred = z["logp"].argmax(1) == z["y"]
    e = {}
    for sub, keep in [("all", lambda q: True), ("answer_yes", lambda q: ans[q] == "yes"), ("answer_no", lambda q: ans[q] == "no")]:
        idx = [i for i, q in enumerate(qid) if q in target and keep(q)]
        hit = np.array([occ[i].argmax() == target[qid[i]] for i in idx])
        e[sub] = {"n": len(idx), "hit1": float(hit.mean()), "hit1_correct": float(hit[pred[idx]].mean())}
    res[os.path.basename(rd.rstrip("/"))] = e
    print(os.path.basename(rd.rstrip("/")), json.dumps({k: (round(v["hit1"], 3), v["n"]) for k, v in e.items()}))
json.dump(res, open(out, "w"), indent=1)
