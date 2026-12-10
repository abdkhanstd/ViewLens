"""Development study on the validation split: which question-state readout carries the most answer information.
Trains small heads on the stored prompt-token states only (no visual tokens) and prints validation accuracy.
usage: python explore_q.py <feat> <data_dir> <ds> [variants]"""
import sys, json, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train_head import load_jsonl, answer_mask

feat, data, ds = sys.argv[1:4]
variants = sys.argv[4].split(",") if len(sys.argv) > 4 else ["layers", "mix", "contrast", "mix_contrast", "mix_zs"]
dev = "cuda"
torch.manual_seed(0); random.seed(0)
meta = json.load(open(f"{feat}/meta.json"))
QL = meta["q_layers"]
mid = QL.index(min(QL, key=lambda x: abs(x - meta["num_layers"] // 2)))
vocab = json.load(open(f"{data}/{ds}_vocab.json"))
S = {s: load_jsonl(f"{data}/{ds}_{s}.jsonl") for s in ["train", "val"]}
need = {r["qid"] for s in S.values() for r in s}
frames = sorted({r["frame"] for s in S.values() for r in s})
Q, T, Z = {}, {}, {}
t0 = time.time()
for fr in frames:
    qd = torch.load(f"{feat}/q/{fr}.pt", weights_only=False)
    for i, qid in enumerate(qd["qids"]):
        if qid in need:
            Q[qid], T[qid], Z[qid] = qd["qlast"][i].clone(), qd["qtext"][i].clone(), qd["cand_logp"][i].float().clone()
print(f"loaded {len(Q)} questions, layers {QL}, mid idx {mid}, {time.time() - t0:.0f}s", flush=True)


def tensors(split):
    rs = S[split]
    q = torch.stack([Q[r["qid"]] for r in rs])  # [n, L, d] fp16
    t = torch.stack([T[r["qid"]] for r in rs])
    z = torch.stack([Z[r["qid"]] for r in rs])
    y = torch.tensor([vocab.index(r["answer"]) for r in rs])
    m = torch.stack([answer_mask(r, vocab) for r in rs])
    return q, t, z, y, m


tr, va = tensors("train"), tensors("val")
L, d, V = tr[0].shape[1], tr[0].shape[2], len(vocab)


class Head(nn.Module):
    def __init__(self, kind, layer=None, h=512):
        super().__init__()
        self.kind, self.layer = kind, layer
        n_in = 3 * d if "contrast" in kind else d
        if "mix" in kind:
            self.w = nn.Parameter(torch.zeros(L))
            self.wt = nn.Parameter(torch.zeros(L))
            self.ln = nn.LayerNorm(d)
            self.lnt = nn.LayerNorm(d)
        self.norm = nn.LayerNorm(n_in)
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, V))
        if kind.endswith("zs"):
            self.a = nn.Parameter(torch.tensor(0.0))

    def forward(self, q, t, z, m):
        if "mix" in self.kind:
            x = (torch.softmax(self.w, 0)[None, :, None] * self.ln(q)).sum(1)
            xt = (torch.softmax(self.wt, 0)[None, :, None] * self.lnt(t)).sum(1)
        else:
            x, xt = q[:, self.layer], t[:, self.layer]
        if "contrast" in self.kind:
            x = torch.cat([x, xt, x - xt], -1)
        logit = self.net(self.norm(x))
        if self.kind.endswith("zs"):
            logit = logit + self.a * z
        return torch.log_softmax(logit.masked_fill(~m, -1e4), -1)


def fit(kind, layer=None, epochs=12, bs=512, lr=1e-3):
    torch.manual_seed(0)
    model = Head(kind, layer).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    n = len(tr[3])
    steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            b = [x[idx].to(dev).float() if x.dtype == torch.float16 else x[idx].to(dev) for x in tr]
            loss = F.nll_loss(model(b[0], b[1], b[2], b[4]), b[3])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        model.eval()
        c = 0
        with torch.no_grad():
            for i in range(0, len(va[3]), 2048):
                b = [x[i:i + 2048].to(dev).float() if x.dtype == torch.float16 else x[i:i + 2048].to(dev) for x in va]
                c += (model(b[0], b[1], b[2], b[4]).argmax(-1) == b[3]).sum().item()
        best = max(best, c / len(va[3]))
    extra = ""
    if "mix" in kind:
        extra = " w=" + ",".join(f"{v:.2f}" for v in torch.softmax(model.w, 0).tolist())
    return best, extra


for v in variants:
    if v == "layers":
        for li, l in enumerate(QL):
            acc, _ = fit("single", li)
            print(f"{ds} single layer {l:2d}: val {100 * acc:.2f}", flush=True)
        for li in [mid]:
            acc, _ = fit("contrast", li)
            print(f"{ds} contrast layer {QL[li]}: val {100 * acc:.2f}", flush=True)
    else:
        acc, ex = fit(v)
        print(f"{ds} {v}: val {100 * acc:.2f}{ex}", flush=True)
