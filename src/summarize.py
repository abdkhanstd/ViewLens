"""Collects run results into one JSON for the paper tables and figures.
usage: python summarize.py <results/feat/ds> <data_dir> <out.json> [seeds, e.g. 0,1,2]
Per head (runs grouped by name without the seed suffix): mean and standard deviation over seeds of every test
metric, cost fields, and per-question-type accuracy (mean over seeds)."""
import sys, os, json, glob, re
import numpy as np

res, data, out = sys.argv[1:4]
SEEDS = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
ds = os.path.basename(res.rstrip("/"))
qtype = {json.loads(l)["qid"]: str(json.loads(l).get("type")) for l in open(os.path.join(data, f"{ds}_test.jsonl"))}
groups = {}
for d in sorted(glob.glob(os.path.join(res, f"{ds}_*_s[0-9]"))):
    if not os.path.exists(f"{d}/metrics.json") or (SEEDS and d[-1] not in SEEDS):
        continue
    groups.setdefault(re.sub(r"_s\d$", "", os.path.basename(d)).replace(ds + "_", "", 1), []).append(d)
summ = {}
for name, ds_runs in groups.items():
    ms = [json.load(open(f"{d}/metrics.json")) for d in ds_runs]
    e = {"n_seeds": len(ms)}
    for k in ms[0]["test"]:
        v = np.array([m["test"][k] for m in ms], float)
        e[k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
    for k in ("params", "train_time_s", "test_time_s", "peak_mem_gb", "n_test"):
        if k in ms[0]:
            e[k] = float(np.mean([m[k] for m in ms]))
    if "val" in ms[0]:
        e["val_acc"] = float(np.mean([m["val"]["acc"] for m in ms]))
    pt = {}
    for d in ds_runs:
        p = f"{d}/test_pred.npz" if os.path.exists(f"{d}/test_pred.npz") else f"{d}/pred.npz"
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        c = z["logp"].argmax(-1) == z["y"]
        t = np.array([qtype.get(str(q)) for q in z["qid"]])
        for ty in set(t):
            pt.setdefault(ty, []).append(float(c[t == ty].mean()))
    e["by_type"] = {ty: [float(np.mean(v)), int(sum(1 for q in qtype.values() if q == ty))] for ty, v in pt.items()}
    summ[name] = e
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(summ, open(out, "w"), indent=1)
for name, e in sorted(summ.items(), key=lambda x: -x[1]["acc"][0]):
    print(f"{name:22s} acc {100 * e['acc'][0]:6.2f}±{100 * e['acc'][1]:.2f}  ece {100 * e['ece'][0]:5.2f}  brier {e['brier'][0]:.4f}  n={e['n_seeds']}")
