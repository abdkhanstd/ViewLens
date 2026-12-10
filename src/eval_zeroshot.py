"""Zero-shot baselines of the frozen VLM from the stored extraction outputs.

ZS-score: closed-vocabulary scoring (first answer token, or option letter for multiple-choice questions),
          restricted to the same answer set as the heads; temperature fit on validation.
ZS-gen:   greedy free-form answer, normalised and matched to the vocabulary (test split only).
"""
import argparse, json, os, re
import numpy as np
import torch
from metrics import fit_temperature, probs, all_metrics
from train_head import load_jsonl, answer_mask

NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "none": "0", "no": "no"}
LETTERS = "ABCDEFGH"


def norm_gen(g, r, vocab):
    if g is None:
        return None
    s = g.strip().lower().strip(" .,:;!\"'")
    if r.get("options"):
        m = re.match(r"^\(?([a-h])\)?[\.\):]?(\s|$)", s)
        if m and LETTERS.lower().index(m.group(1)) < len(r["options"]):
            return r["options"][LETTERS.lower().index(m.group(1))]
        for o in r["options"]:
            if s.startswith(o.lower().rstrip(".")):
                return o
        return None
    s = NUM.get(s, s) if not r["suffix"].startswith("Answer yes or no") else s
    if s in vocab:
        return s
    first = s.split()[0] if s.split() else s
    first = NUM.get(first, first)
    if first in vocab:
        return first
    for v in sorted(vocab, key=len, reverse=True):
        if s.startswith(v):
            return v
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    vocab = json.load(open(f"{a.data}/{a.ds}_vocab.json"))
    res = {}
    preds = {}
    for split in ["val", "test"]:
        recs = load_jsonl(f"{a.data}/{a.ds}_{split}.jsonl")
        by = {}
        for r in recs:
            by.setdefault(r["frame"], []).append(r)
        lp, ys, gens, qids, rr = [], [], [], [], []
        for f, rs in by.items():
            qd = torch.load(f"{a.feat}/q/{f}.pt")
            idx = {q: i for i, q in enumerate(qd["qids"])}
            for r in rs:
                i = idx[r["qid"]]
                c = qd["cand_logp"][i].float().clone()
                m = answer_mask(r, vocab)
                c[~m] = -1e4
                lp.append(c); ys.append(vocab.index(r["answer"])); gens.append(qd["gen"][i]); qids.append(r["qid"]); rr.append(r)
        lp = torch.stack(lp).numpy(); ys = np.array(ys)
        preds[split] = (lp, ys, gens, qids, rr)
    T = fit_temperature(preds["val"][0], preds["val"][1])
    lp, ys, gens, qids, rr = preds["test"]
    res["score"] = {"T": T, "test": all_metrics(probs(lp, T), ys), "test_uncal": all_metrics(probs(lp, 1.0), ys)}
    g = [norm_gen(x, r, vocab) for x, r in zip(gens, rr)]
    gc = np.array([gg == r["answer"] for gg, r in zip(g, rr)])
    res["gen"] = {"acc": float(gc.mean()), "unparsed": float(np.mean([gg is None for gg in g]))}
    tag = a.tag or f"{a.ds}_ZS"
    od = f"{a.out}/{tag}"
    os.makedirs(od, exist_ok=True)
    json.dump(res, open(f"{od}/metrics.json", "w"), indent=1)
    np.savez_compressed(f"{od}/test_pred.npz", logp=lp.astype(np.float32), y=ys, qid=np.array(qids), T=T, gen_correct=gc)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
