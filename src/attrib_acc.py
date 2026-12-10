"""Accuracy on the DriveLM questions that name a position (the attribution subset), for the original images, the
permuted images (camera labels kept, images moved to other slots) and the head without images.
usage (from ~/dv): python src/attrib_acc.py data_proc results/attrib_acc.json"""
import json, os, re, sys
import numpy as np

data, out = sys.argv[1:3]
pat = re.compile(r"to the (front left|front right|back left|back right|front|back) of the ego")
sub, ans = set(), {}
for l in open(os.path.join(data, "drivelm_test.jsonl")):
    r = json.loads(l)
    if pat.search(r["question"]):
        sub.add(r["qid"])
        ans[r["qid"]] = r["answer"]


def acc(path):
    z = np.load(path, allow_pickle=True)
    q = [str(x) for x in z["qid"]]
    idx = [i for i, x in enumerate(q) if x in sub]
    ok = z["logp"][idx].argmax(1) == z["y"][idx]
    yes = np.array([ans[q[i]] == "yes" for i in idx])
    return {"n": len(idx), "acc": float(ok.mean()), "acc_yes": float(ok[yes].mean()), "acc_no": float(ok[~yes].mean())}


res = {}
for h in ["VSR_POOL", "VSR", "FLAT"]:
    res[h] = {"orig": acc(f"results/attrib/drivelm_{h}_s0/pred.npz"), "perm": acc(f"results/attrib_perm/drivelm_{h}_s0/pred.npz")}
res["BLIND_V"] = {"orig": acc("results/abl/drivelm/drivelm_BLIND_V_s0/test_pred.npz")}
res["yes_share"] = float(np.mean([a == "yes" for a in ans.values()]))
for k, v in res.items():
    print(k, json.dumps(v))
json.dump(res, open(out, "w"), indent=1)
