"""Per-question-type accuracy of every run in a results folder.
usage: python by_type.py <results/feat/ds> <data_dir> [field]"""
import sys, os, json, glob
import numpy as np

res, data = sys.argv[1], sys.argv[2]
field = sys.argv[3] if len(sys.argv) > 3 else "type"
ds = os.path.basename(res.rstrip("/"))
qtype = {}
with open(os.path.join(data, f"{ds}_test.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        qtype[r["qid"]] = str(r.get(field))
runs = {}
for d in sorted(glob.glob(os.path.join(res, f"{ds}_*_s*"))):
    p = os.path.join(d, "test_pred.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p, allow_pickle=True)
    name = os.path.basename(d).replace(ds + "_", "")
    runs[name] = (z["logp"].argmax(-1) == z["y"], [str(q) for q in z["qid"]])
types = sorted(set(qtype.values()))
print(f"{'type':16s} {'n':>6s} " + " ".join(f"{k:>14s}" for k in runs))
for t in types + ["ALL"]:
    row, n = [], 0
    for k, (c, q) in runs.items():
        m = np.array([t == "ALL" or qtype.get(x) == t for x in q])
        n = int(m.sum())
        row.append(f"{100 * c[m].mean():14.2f}" if n else f"{'-':>14s}")
    print(f"{t:16s} {n:6d} " + " ".join(row))
