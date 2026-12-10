"""Additional paired tests on the test splits (scene clusters, MAPLM frames are their own clusters):
 abl     ViewLens minus each ablation variant, the blank-reading head and the image-free head, seeds 0-2 (seed-averaged correctness,
         cluster bootstrap with 2000 resamples, McNemar on seed 0)
 metric  95% bootstrap intervals for the differences in Brier score, AURC and risk at 80% coverage between ViewLens
         and the strongest baselines, seeds 0-4 (metric averaged over seeds within each resample)
usage (from ~/dv): python src/extra_tests.py data_proc results/extra_tests.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from metrics import cluster_bootstrap, mcnemar, probs, brier, aurc, risk_at_coverage

data, out = sys.argv[1:3]
GRP = {"nuscenes_qa": "q3b_nus", "drivelm": "q3b_nus", "maplm": "q3b_maplm"}
ABL = ["STACKC", "VSR_POOL_NONULL", "VSR_POOL_L27", "STACKC_L27", "VSR", "BLIND_V", "BLIND_T", "BLIND"]
MET = ["FLAT_Q27", "PROBE_MLP_Q27", "STACKC", "FLAT", "PROBE_MLP"]


def run_dir(ds, head, s):
    for r in (f"results/{GRP[ds]}/{ds}/{ds}_{head}_s{s}", f"results/abl/{ds}/{ds}_{head}_s{s}"):
        if os.path.exists(f"{r}/test_pred.npz"):
            return r
    return None


def load(r):
    z = np.load(f"{r}/test_pred.npz")
    o = np.argsort(z["qid"])
    return z["qid"][o], probs(z["logp"][o], float(z["T"])), z["y"][o]


res = {}
for ds in GRP:
    recs = {json.loads(l)["qid"]: json.loads(l) for l in open(f"{data}/{ds}_test.jsonl")}
    frames = {json.loads(l)["frame"]: json.loads(l) for l in open(f"{data}/{'maplm' if ds == 'maplm' else 'nus'}_frames.jsonl")}
    ref = {s: load(run_dir(ds, "VSR_POOL", s)) for s in range(5)}
    qid = ref[0][0]
    cl = np.array([frames[recs[q]["frame"]].get("scene", recs[q]["frame"]) for q in qid])
    e = {"abl": {}, "metric": {}}
    ra3 = np.mean([ref[s][1].argmax(1) == ref[s][2] for s in range(3)], 0)
    for h in ABL:
        runs = [run_dir(ds, h, s) for s in range(3)]
        if not all(runs):
            continue
        b = [load(r) for r in runs]
        assert all((x[0] == qid).all() for x in b)
        ba = np.mean([x[1].argmax(1) == x[2] for x in b], 0)
        diff, lo, hi, p = cluster_bootstrap(ra3, ba, cl)
        e["abl"][h] = {"diff": diff, "ci": [lo, hi], "p_boot": p,
                       "mcnemar_p": mcnemar(ref[0][1].argmax(1) == ref[0][2], b[0][1].argmax(1) == b[0][2])}
    uniq, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(2000)]
    fns = {"brier": brier, "aurc": aurc, "risk@80": lambda p, y: risk_at_coverage(p, y, 0.8)}
    for h in MET:
        runs = [run_dir(ds, h, s) for s in range(5)]
        if not all(runs):
            continue
        b = [load(r) for r in runs]
        e["metric"][h] = {}
        for m, f in fns.items():
            point = np.mean([f(ref[s][1], ref[s][2]) for s in range(5)]) - np.mean([f(x[1], x[2]) for x in b])
            boots = np.array([np.mean([f(ref[s][1][d], ref[s][2][d]) for s in range(5)]) - np.mean([f(x[1][d], x[2][d]) for x in b]) for d in draws])
            p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
            e["metric"][h][m] = {"diff": float(point), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "p_boot": float(min(1.0, max(p, 1 / 2000)))}
        print(ds, h, json.dumps({m: round(v["diff"], 4) for m, v in e["metric"][h].items()}), flush=True)
    res[ds] = e
    print(ds, json.dumps({h: [round(100 * v["diff"], 2), round(v["p_boot"], 4)] for h, v in e["abl"].items()}), flush=True)
json.dump(res, open(out, "w"), indent=1)
