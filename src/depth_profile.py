"""Depth profile: test accuracy of an MLP probe on the last prompt token at every stored layer, for the full
multi-camera prompt (fused) and for the text-only prompt (no images). The question states are loaded once.
Probe and optimiser settings follow the probe heads (hidden 512, AdamW 1e-3, weight decay 0.05, one-cycle schedule,
12 epochs, model selection on validation accuracy). One seed.
usage: python depth_profile.py <feat> <data_dir> <ds> <out.json>"""
import sys, json, random
import numpy as np
import torch
import torch.nn.functional as F
from heads import PROBE
from train_head import load_jsonl, answer_mask

feat, data, ds, out = sys.argv[1:5]
torch.manual_seed(0); random.seed(0); np.random.seed(0)
vocab = json.load(open(f"{data}/{ds}_vocab.json"))
meta = json.load(open(f"{feat}/meta.json"))
S = {s: load_jsonl(f"{data}/{ds}_{s}.jsonl") for s in ["train", "val", "test"]}
need = {r["qid"] for rs in S.values() for r in rs}
Q, T = {}, {}
for fr in sorted({r["frame"] for rs in S.values() for r in rs}):
    qd = torch.load(f"{feat}/q/{fr}.pt")
    for i, qid in enumerate(qd["qids"]):
        if qid in need:
            Q[qid], T[qid] = qd["qlast"][i].clone(), qd["qtext"][i].clone()


def tensors(split, src):
    rs = [r for r in S[split] if r["qid"] in src]
    return (torch.stack([src[r["qid"]] for r in rs]), torch.tensor([vocab.index(r["answer"]) for r in rs]),
            torch.stack([answer_mask(r, vocab) for r in rs]))


def acc_of(model, X, y, am, li):
    model.eval()
    c = 0
    with torch.no_grad():
        for b in range(0, len(y), 2048):
            o = model(X[b:b + 2048, li].cuda().float(), am[b:b + 2048].cuda())
            c += (o.argmax(1).cpu() == y[b:b + 2048]).sum().item()
    return c / len(y)


res = {"ds": ds, "layers": meta["q_layers"]}
for name, src in [("fused", Q), ("text", T)]:
    D = {s: tensors(s, src) for s in S}
    X, y, am = D["train"]
    rows = []
    for li, L in enumerate(meta["q_layers"]):
        torch.manual_seed(0)
        model = PROBE(X.shape[-1], vocab, hidden=512).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
        bs, ep = 256, 12
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=ep * ((len(y) + bs - 1) // bs), pct_start=0.1)
        best, state = -1, None
        for e in range(ep):
            model.train()
            perm = torch.randperm(len(y))
            for b in range(0, len(y), bs):
                i = perm[b:b + bs]
                loss = F.nll_loss(model(X[i, li].cuda().float(), am[i].cuda()), y[i].cuda())
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            v = acc_of(model, *D["val"], li)
            if v > best:
                best, state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
        model.load_state_dict(state)
        t = acc_of(model, *D["test"], li)
        rows.append({"layer": L, "val": best, "test": t})
        print(name, L, round(best, 4), round(t, 4), flush=True)
    res[name] = rows
json.dump(res, open(out, "w"), indent=1)
