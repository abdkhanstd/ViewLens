"""Attribution checks on DriveLM questions that name a position around the ego car (see attrib_eval.py).
1) Original images: hit@1 with a scene-level bootstrap 95% interval, and hit@1 per named position.
2) Permuted images (corrupt.py type perm): the images are moved to other camera slots by a derangement while the camera
   labels stay. hit@1 is measured against the slot whose label names the position (label) and against the slot that now
   shows the image of the named camera (content). An attribution that follows the image content scores high on content.
usage: python attrib_perm.py <data_dir> <perm.json> <orig_dir> <perm_dir> <out.json> <run name> [<run name> ...]"""
import sys, json, re, os
import numpy as np

data, perm_p, orig_dir, perm_dir, out = sys.argv[1:6]
names = sys.argv[6:]
DIR = {"front left": "CAM_FRONT_LEFT", "front right": "CAM_FRONT_RIGHT", "back left": "CAM_BACK_LEFT",
       "back right": "CAM_BACK_RIGHT", "front": "CAM_FRONT", "back": "CAM_BACK"}
pat = re.compile(r"to the (front left|front right|back left|back right|front|back) of the ego")
fr = {}
for l in open(os.path.join(data, "nus_frames.jsonl")):
    r = json.loads(l)
    fr[r["frame"]] = ([v[0] for v in r["views"]], r.get("scene", r["frame"]))
perm = json.load(open(perm_p))
target, pos, scene, frame = {}, {}, {}, {}
for l in open(os.path.join(data, "drivelm_test.jsonl")):
    r = json.loads(l)
    m = pat.search(r["question"])
    if m:
        target[r["qid"]] = fr[r["frame"]][0].index(DIR[m.group(1)])
        pos[r["qid"]], scene[r["qid"]], frame[r["qid"]] = m.group(1), fr[r["frame"]][1], r["frame"]
rng = np.random.default_rng(0)


def boot(hit, sc, n=2000):
    u = sorted(set(sc))
    idx = {s: [] for s in u}
    for i, s in enumerate(sc):
        idx[s].append(i)
    groups = [np.array(idx[s]) for s in u]
    sums = np.array([hit[g].sum() for g in groups]); cnts = np.array([len(g) for g in groups])
    vals = []
    for _ in range(n):
        b = rng.integers(len(u), size=len(u))
        vals.append(sums[b].sum() / cnts[b].sum())
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


res = {"n_questions": len(target), "chance": 1 / 6}
for nm in names:
    e = {}
    z = np.load(os.path.join(orig_dir, nm, "pred.npz"), allow_pickle=True)
    q = [str(x) for x in z["qid"]]
    idx = [i for i, x in enumerate(q) if x in target]
    top = z["occ"][idx].argmax(1)
    hit = np.array([top[j] == target[q[i]] for j, i in enumerate(idx)], dtype=float)
    sc = [scene[q[i]] for i in idx]
    e["orig"] = {"n": len(idx), "hit1": float(hit.mean()), "ci": boot(hit, sc),
                 "by_position": {p: float(hit[[j for j, i in enumerate(idx) if pos[q[i]] == p]].mean()) for p in DIR},
                 "n_by_position": {p: int(sum(pos[q[i]] == p for i in idx)) for p in DIR}}
    pdir = os.path.join(perm_dir, nm, "pred.npz")
    if os.path.exists(pdir):
        z = np.load(pdir, allow_pickle=True)
        q = [str(x) for x in z["qid"]]
        idx = [i for i, x in enumerate(q) if x in target]
        top = z["occ"][idx].argmax(1)
        lab = np.array([top[j] == target[q[i]] for j, i in enumerate(idx)], dtype=float)
        con = np.array([top[j] == perm[frame[q[i]]].index(target[q[i]]) for j, i in enumerate(idx)], dtype=float)
        sc = [scene[q[i]] for i in idx]
        acc = float((z["logp"][idx].argmax(1) == z["y"][idx]).mean())
        e["perm"] = {"n": len(idx), "hit1_label": float(lab.mean()), "ci_label": boot(lab, sc),
                     "hit1_content": float(con.mean()), "ci_content": boot(con, sc), "acc": acc}
    res[nm] = e
    print(nm, json.dumps(e))
json.dump(res, open(out, "w"), indent=1)
