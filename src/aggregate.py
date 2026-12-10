"""Summarise head runs: mean and standard deviation over seeds, and paired tests of the proposed head against
each baseline (cluster bootstrap over scenes, McNemar on seed-0 predictions; majority vote over seeds is not used).
usage: python aggregate.py <results/feat/ds> <data_dir> [--ref VSR_POOL] [--cluster scene|frame]
Writes summary.json next to the runs and prints a table.
"""
import argparse, glob, json, os
import numpy as np
from metrics import cluster_bootstrap, mcnemar, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("res")
    ap.add_argument("data")
    ap.add_argument("--ref", default="VSR_POOL")
    ap.add_argument("--cluster", default="scene")
    a = ap.parse_args()
    runs = {}
    for p in glob.glob(f"{a.res}/*/metrics.json"):
        m = json.load(open(p))
        if "seed" not in m:
            continue
        key = os.path.basename(os.path.dirname(p)).rsplit("_s", 1)[0]
        runs.setdefault(key, []).append((m, os.path.dirname(p)))
    ds = next(iter(runs.values()))[0][0]["ds"]
    recs = {json.loads(l)["qid"]: json.loads(l) for l in open(f"{a.data}/{ds}_test.jsonl")}
    frames = {json.loads(l)["frame"]: json.loads(l) for l in open(f"{a.data}/{'maplm' if ds == 'maplm' else 'nus'}_frames.jsonl")}

    def correct(run_dir):
        z = np.load(f"{run_dir}/test_pred.npz")
        p = probs(z["logp"], float(z["T"]))
        order = np.argsort(z["qid"])
        return z["qid"][order], (p.argmax(1) == z["y"])[order]

    summ = {}
    for key, lst in sorted(runs.items()):
        lst.sort(key=lambda t: t[0]["seed"])
        row = {"n_seeds": len(lst), "params": lst[0][0]["params"], "train_time_s": float(np.mean([m["train_time_s"] for m, _ in lst])),
               "peak_mem_gb": float(np.mean([m["peak_mem_gb"] for m, _ in lst]))}
        for met in ["acc", "ece", "brier", "nll", "aurc", "risk@80"]:
            v = [m["test"][met] for m, _ in lst]
            row[met] = (float(np.mean(v)), float(np.std(v)))
        row["acc_uncal_ece"] = float(np.mean([m["test_uncal"]["ece"] for m, _ in lst]))
        summ[key] = row
    zs = f"{a.res}/zeroshot/metrics.json"
    if os.path.exists(zs):
        summ["zeroshot"] = json.load(open(zs))
    ref_keys = [k for k in runs if k.endswith(a.ref)]
    if ref_keys:
        rk = ref_keys[0]
        rq, rc = correct(runs[rk][0][1])
        cl = np.array([frames[recs[q]["frame"]].get("scene", recs[q]["frame"]) if a.cluster == "scene" else recs[q]["frame"] for q in rq])
        tests = {}
        for key, lst in runs.items():
            if key == rk:
                continue
            bq, bc = correct(lst[0][1])
            assert (bq == rq).all()
            # seed-averaged accuracy per question for the bootstrap, seed-0 for McNemar
            ra = np.mean([correct(d)[1] for _, d in runs[rk]], 0)
            ba = np.mean([correct(d)[1] for _, d in lst], 0)
            diff, lo, hi, p = cluster_bootstrap(ra, ba, cl)
            tests[key] = {"diff": diff, "ci": [lo, hi], "p_boot": p, "mcnemar_p": mcnemar(rc, bc)}
        summ["tests_vs_" + rk] = tests
    json.dump(summ, open(f"{a.res}/summary.json", "w"), indent=1)
    for k, r in summ.items():
        if isinstance(r, dict) and "acc" in r and isinstance(r["acc"], tuple):
            print(f"{k:28s} acc {100 * r['acc'][0]:.2f}±{100 * r['acc'][1]:.2f}  ece {100 * r['ece'][0]:.2f}  brier {r['brier'][0]:.4f}  aurc {r['aurc'][0]:.4f}  params {r['params']}")
    if ref_keys:
        for k, t in summ["tests_vs_" + rk].items():
            print(f"{rk} - {k}: {100 * t['diff']:+.2f} [{100 * t['ci'][0]:+.2f},{100 * t['ci'][1]:+.2f}] p={t['p_boot']:.4f} mcnemar={t['mcnemar_p']:.4g}")


if __name__ == "__main__":
    main()
