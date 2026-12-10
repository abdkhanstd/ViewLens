"""Development study 2 (validation split only): readouts over several prompt-token layers, with and without the
image-ablated (text-only) counterfactual state, and with per-question routing over layers.
usage: python explore_q2.py <feat> <data_dir> <ds> <spec;spec;...>
spec: kind:layers[:h]  kind in single, contrast, stack, stackc, route, routec ; layers like 21-24-27-30-33"""
import sys, json, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train_head import load_jsonl, answer_mask

feat, data, ds, specs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(";")
dev = "cuda"
meta = json.load(open(f"{feat}/meta.json"))
QL = meta["q_layers"]
vocab = json.load(open(f"{data}/{ds}_vocab.json"))
S = {s: load_jsonl(f"{data}/{ds}_{s}.jsonl") for s in ["train", "val"]}
need = {r["qid"] for s in S.values() for r in s}
frames = sorted({r["frame"] for s in S.values() for r in s})
Q, T = {}, {}
for fr in frames:
    qd = torch.load(f"{feat}/q/{fr}.pt", weights_only=False)
    for i, qid in enumerate(qd["qids"]):
        if qid in need:
            Q[qid], T[qid] = qd["qlast"][i].clone(), qd["qtext"][i].clone()


def tensors(split):
    rs = S[split]
    return (torch.stack([Q[r["qid"]] for r in rs]), torch.stack([T[r["qid"]] for r in rs]),
            torch.tensor([vocab.index(r["answer"]) for r in rs]), torch.stack([answer_mask(r, vocab) for r in rs]),
            [r["type"] for r in rs])


tr, va = tensors("train"), tensors("val")
d, V = tr[0].shape[2], len(vocab)
types = sorted(set(va[4]))
vt = np.array(va[4])


class Head(nn.Module):
    def __init__(self, kind, li, h):
        super().__init__()
        self.kind, self.li = kind, li
        self.c = kind in ("contrast", "stackc", "routec")
        f = 3 * d if self.c else d
        n = len(li)
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(f), nn.Linear(f, h)) for _ in range(n)])
        if kind.startswith("route"):
            self.router = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n))  # from the text-only state at the middle layer
            self.rl = len(QL) // 2
            n_out = h
        else:
            n_out = n * h
        self.net = nn.Sequential(nn.GELU(), nn.Dropout(0.1), nn.Linear(n_out, 2 * h), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * h, V))

    def forward(self, q, t, m, ret=False):
        fs = []
        for j, l in enumerate(self.li):
            x = torch.cat([q[:, l], t[:, l], q[:, l] - t[:, l]], -1) if self.c else q[:, l]
            fs.append(self.proj[j](x))
        fs = torch.stack(fs, 1)  # [B, n, h]
        w = None
        if self.kind.startswith("route"):
            w = torch.softmax(self.router(t[:, self.rl]), -1)
            z = (w[..., None] * fs).sum(1)
        else:
            z = fs.flatten(1)
        out = torch.log_softmax(self.net(z).masked_fill(~m, -1e4), -1)
        return (out, w) if ret else out


def to(x):
    return x.to(dev).float() if x.dtype == torch.float16 else x.to(dev)


def fit(kind, li, h, epochs=12, bs=512, lr=1e-3):
    torch.manual_seed(0)
    model = Head(kind, li, h).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    n = len(tr[2])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((n + bs - 1) // bs), pct_start=0.1)
    best, best_pt, best_w = 0, None, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.nll_loss(model(to(tr[0][idx]), to(tr[1][idx]), to(tr[3][idx])), to(tr[2][idx]))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        model.eval()
        pred, ws = [], []
        with torch.no_grad():
            for i in range(0, len(va[2]), 2048):
                o, w = model(to(va[0][i:i + 2048]), to(va[1][i:i + 2048]), to(va[3][i:i + 2048]), ret=True)
                pred.append(o.argmax(-1).cpu())
                if w is not None:
                    ws.append(w.cpu())
        c = (torch.cat(pred) == va[2]).numpy()
        if c.mean() > best:
            best = c.mean()
            best_pt = {t: c[vt == t].mean() for t in types}
            best_w = torch.cat(ws) if ws else None
    return best, best_pt, npar, best_w


print("spec".ljust(34) + "params".rjust(10) + "  val  " + " ".join(t[:10].rjust(10) for t in types), flush=True)
for sp in specs:
    parts = sp.split(":")
    kind, layers = parts[0], [int(x) for x in parts[1].split("-")]
    h = int(parts[2]) if len(parts) > 2 else 256
    li = [QL.index(l) for l in layers]
    acc, pt, npar, w = fit(kind, li, h)
    print(sp.ljust(34) + f"{npar:10d}  {100 * acc:5.2f} " + " ".join(f"{100 * pt[t]:10.2f}" for t in types), flush=True)
    if w is not None:
        for t in types:
            print("   route weights " + t[:12].ljust(12) + " " + " ".join(f"{v:.2f}" for v in w[torch.tensor(vt == t)].mean(0).tolist()), flush=True)
