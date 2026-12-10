"""Mask-based leave-one-camera-out attribution (run_loo_attrib.sh) on DriveLM questions that name a position.
For each readout the predicted answer comes from the unmasked reading. The attribution of a question is the camera slot
whose hiding (attention mask, flagged reading) lowers the log-probability of that answer the most. Reported: hit@1 against
the named slot on the original images, and against the labelled slot and the content slot on the permuted images, with
scene-bootstrap 95% intervals. Also the prompt slots of the misattributed top cameras of the head-level ViewLens
attribution (results/attrib, dropping one camera reading), to check the effect of cross-view mixing.
usage: python loo_attrib.py <data_dir> <perm.json> <results/loo> <results/attrib> <out.json>"""
import sys, json, re, os
import numpy as np

data, perm_p, loo, attrib, out = sys.argv[1:6]
DIR = {"front left": "CAM_FRONT_LEFT", "front right": "CAM_FRONT_RIGHT", "back left": "CAM_BACK_LEFT",
       "back right": "CAM_BACK_RIGHT", "front": "CAM_FRONT", "back": "CAM_BACK"}
pat = re.compile(r"to the (front left|front right|back left|back right|front|back) of the ego")
fr = {}
for l in open(os.path.join(data, "nus_frames.jsonl")):
    r = json.loads(l)
    fr[r["frame"]] = ([v[0] for v in r["views"]], r.get("scene", r["frame"]))
perm = json.load(open(perm_p))
target, scene, frame, yes = {}, {}, {}, {}
for l in open(os.path.join(data, "drivelm_test.jsonl")):
    r = json.loads(l)
    m = pat.search(r["question"])
    if m:
        target[r["qid"]] = fr[r["frame"]][0].index(DIR[m.group(1)])
        scene[r["qid"]], frame[r["qid"]], yes[r["qid"]] = fr[r["frame"]][1], r["frame"], r["answer"] == "yes"
rng = np.random.default_rng(0)


def boot(hit, sc, n=2000):
    u = sorted(set(sc))
    pos = {s: i for i, s in enumerate(u)}
    g = np.array([pos[s] for s in sc])
    sums = np.bincount(g, weights=hit, minlength=len(u)); cnts = np.bincount(g, minlength=len(u))
    vals = []
    for _ in range(n):
        b = rng.integers(len(u), size=len(u))
        vals.append(sums[b].sum() / cnts[b].sum())
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def load(p):
    z = np.load(p, allow_pickle=True)
    q = [str(x) for x in z["qid"]]
    return {x: i for i, x in enumerate(q)}, z["logp"], z["y"]


res = {"n_questions": len(target)}
for run in ["drivelm_PROBE_MLP_Q27_s0", "drivelm_STACKC_s0", "drivelm_FLAT_Q27_s0", "drivelm_VSR_POOL_s0"]:
    e = {}
    for src in ["orig", "perm"]:
        base = os.path.join(loo, f"{src}_k0", run, "pred.npz")
        if not os.path.exists(base) or not all(os.path.exists(os.path.join(loo, f"{src}_k{k}_flag", run, "pred.npz")) for k in range(6)):
            continue
        qi, lp, y = load(base)
        qs = [q for q in target if q in qi]
        ii = np.array([qi[q] for q in qs])
        pred = lp[ii].argmax(1)
        drop = np.zeros((len(qs), 6))
        for k in range(6):
            qk, lk, _ = load(os.path.join(loo, f"{src}_k{k}_flag", run, "pred.npz"))
            jj = np.array([qk[q] for q in qs])
            drop[:, k] = lp[ii, pred] - lk[jj, pred]
        top = drop.argmax(1)
        lab = np.array([top[j] == target[q] for j, q in enumerate(qs)], float)
        sc = [scene[q] for q in qs]
        ok = pred == y[ii]
        f = {"n": len(qs), "acc": round(float(ok.mean()), 4), "hit1": round(float(lab.mean()), 4), "ci": boot(lab, sc),
             "hit1_yes": round(float(lab[[yes[q] for q in qs]].mean()), 4), "hit1_correct": round(float(lab[ok].mean()), 4),
             "top_slot_share": [round(float((top == k).mean()), 4) for k in range(6)]}
        if src == "perm":
            con = np.array([top[j] == perm[frame[q]].index(target[q]) for j, q in enumerate(qs)], float)
            f.update(hit1_content=round(float(con.mean()), 4), ci_content=boot(con, sc))
        e[src] = f
    res[run] = e
    print(run, json.dumps(e), flush=True)

# where the head-level ViewLens attribution puts its misattributed top cameras (prompt slot order)
p = os.path.join(attrib, "drivelm_VSR_POOL_s0", "pred.npz")
if os.path.exists(p):
    z = np.load(p, allow_pickle=True)
    q = [str(x) for x in z["qid"]]
    idx = [i for i, x in enumerate(q) if x in target]
    top = z["occ"][idx].argmax(1)
    tg = np.array([target[q[i]] for i in idx])
    miss = top != tg
    res["viewlens_head_misattributed"] = {"n": int(miss.sum()),
                                          "top_slot_share": [round(float((top[miss] == k).mean()), 4) for k in range(6)],
                                          "named_slot_share": [round(float((tg[miss] == k).mean()), 4) for k in range(6)],
                                          "hit1_by_named_slot": [round(float((top[tg == k] == k).mean()), 4) for k in range(6)]}
    print("viewlens_head_misattributed", json.dumps(res["viewlens_head_misattributed"]))
json.dump(res, open(out, "w"), indent=1)
