"""Answer balance and majority baselines of the benchmark splits.
For each benchmark: share of 'yes' among yes/no test questions, and the test accuracy of two majority baselines
fitted on the training questions (the most frequent answer overall within the answer set of the question, and the
most frequent answer per question type).
usage: python data_stats.py <data_dir> <out.json>"""
import json, sys, collections

data, out = sys.argv[1:3]
res = {}
for ds in ["nuscenes_qa", "drivelm", "maplm"]:
    tr = [json.loads(l) for l in open(f"{data}/{ds}_train.jsonl")]
    te = [json.loads(l) for l in open(f"{data}/{ds}_test.jsonl")]
    allc = collections.Counter(r["answer"] for r in tr)
    typc = collections.defaultdict(collections.Counter)
    for r in tr:
        typc[r["type"]][r["answer"]] += 1

    def pick(cnt, r):
        opts = r.get("options") or (["yes", "no"] if r["answer"] in ("yes", "no") else None)
        cands = [a for a, _ in cnt.most_common() if opts is None or a in opts]
        return cands[0] if cands else None

    yn = [r for r in te if r["answer"] in ("yes", "no")]
    res[ds] = {"n_test": len(te), "yes_share_test": (sum(r["answer"] == "yes" for r in yn) / len(yn)) if yn else None,
               "n_yes_no_test": len(yn),
               "majority_overall": sum(pick(allc, r) == r["answer"] for r in te) / len(te),
               "majority_per_type": sum(pick(typc[r["type"]], r) == r["answer"] for r in te) / len(te),
               "types_test": dict(collections.Counter(r["type"] for r in te))}
    print(ds, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[ds].items()}))
json.dump(res, open(out, "w"), indent=1)
