"""Train and evaluate a readout head on cached frozen-VLM features.

Heads: VSR_POOL (ViewLens, the proposed head) and its variants in QV_HEADS, read from the view-isolated question
states; baselines VFR (per-view operators), FLAT (token attention), PROBE_LIN, PROBE_MLP, BLIND (probe on a text-only
question encoding), STACK and STACKC (depth stacks), BLIND_V (the same head on the blank reading, image tokens hidden) and BLIND_T
(the same head on the question-only prompt, image-free).
Model selection: best validation accuracy over epochs. Temperature scaling is fit on validation.
Writes <out>/<tag>/{metrics.json, test_pred.npz, val_pred.npz, head.pt}.
"""
import argparse, json, os, time, random
import numpy as np
import torch
import torch.nn.functional as F
from heads import VFR, FLAT, PROBE, VSR
from metrics import fit_temperature, probs, all_metrics

QV_HEADS = {"VSR": {}, "VSR_POOL": {"pool": True}, "VSR_NONULL": {"use_null": False},
            "STACK": {"use_views": False, "use_null": False}, "STACKC": {"use_views": False},
            "VSR_POOL_NONULL": {"pool": True, "use_null": False},
            "BLIND_V": {"use_views": False, "use_null": False},  # BLIND_V: the head on the blank row (image tokens hidden)
            "BLIND_T": {"use_views": False, "use_null": False}}  # BLIND_T: the same head on the text-only prompt (no images)
# The blank row hides the image tokens, but the text positions after each image (delimiters, later camera labels) were
# cached after attending to the images, so it is not image-free. BLIND_T reads the question-only prompt (qtext) at the same
# layers and is the image-free reference.


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--head", default="VFR")
    ap.add_argument("--ops", default="NOR,SUM,MIX,GLB")
    ap.add_argument("--vis_layer", type=int, default=-1, help="-1: middle layer stored")
    ap.add_argument("--q_layer", type=int, default=-1)
    ap.add_argument("--q_source", default="fused", choices=["fused", "text"])
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--frames_per_batch", type=int, default=16)
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--qv_feat", default="", help="folder with qv/ view-isolated states (VSR and STACK heads)")
    ap.add_argument("--drop_view", type=float, default=0.0, help="probability of hiding one random view per training frame")
    ap.add_argument("--qv_sel", default="", help="subset of the stored view-state layers, e.g. 30 or 21,24")
    ap.add_argument("--configs", default="", help="JSON list of argument overrides trained one after another on one feature load")
    return ap.parse_args()


class Store:
    """Keeps frame visual tokens (padded per view) and question states in CPU memory."""

    def __init__(self, feat, frames, vis_layer, q_layer, q_source, qids_needed, need_vis=True, qv_feat="", qv_sel="", keep_all_q=False,
                 need_qt=False):
        meta = json.load(open(f"{feat}/meta.json"))
        self.meta = meta
        self.vis_layer = meta["vis_layers"][len(meta["vis_layers"]) // 2] if vis_layer == -1 else vis_layer
        self.keep_all_q, self.qv_idx = keep_all_q, None  # keep_all_q: every stored layer (several configs per load)
        self.set_q_layer(q_layer)
        self.vis, self.vmask, self.q, self.cand, self.gen, self.qv, self.qt = {}, {}, {}, {}, {}, {}, {}
        # qv_flag: row 'all views except flagged failed cameras'; kdead: frame -> view indices removed from the head
        self.qv_flag, self.qv_views, self.kdead, self.use_flag = {}, {}, {}, False
        key = "qlast" if q_source == "fused" else "qtext"
        for fr in frames:
            qd = torch.load(f"{feat}/q/{fr}.pt")
            for i, qid in enumerate(qd["qids"]):
                if qid in qids_needed:
                    self.q[qid] = qd[key][i].clone() if keep_all_q else qd[key][i, self.qi].clone()
                    self.cand[qid] = qd["cand_logp"][i]
                    self.gen[qid] = qd["gen"][i]
            if qv_feat:
                vd = torch.load(f"{qv_feat}/qv/{fr}.pt", weights_only=False)
                sel = [int(x) for x in qv_sel.split(",")] if qv_sel else vd["layers"]
                li = [vd["layers"].index(l) for l in sel]
                self.qv_layers, self.qv_views[fr] = sel, vd["views"]
                for i, qid in enumerate(vd["qids"]):
                    if qid in qids_needed:
                        self.qv[qid] = vd["states"][i][:, li].clone()
                        if "states_flag" in vd:
                            self.qv_flag[qid] = vd["states_flag"][i][li].clone()
                if need_qt:  # text-only question states at the view-state layers (BLIND_T)
                    lt = [meta["q_layers"].index(l) for l in sel]
                    for i, qid in enumerate(qd["qids"]):
                        if qid in qids_needed:
                            self.qt[qid] = qd["qtext"][i, lt].clone()
            if need_vis:
                fd = torch.load(f"{feat}/frames/{fr}.pt")
                v = fd["vis"][self.vis_layer]
                lens = fd["view_len"]
                K, N = len(lens), max(lens)
                pad = torch.zeros(K, N, v.shape[-1], dtype=torch.float16)
                m = torch.zeros(K, N, dtype=torch.bool)
                o = 0
                for k, n in enumerate(lens):
                    pad[k, :n] = v[o:o + n]
                    m[k, :n] = True
                    o += n
                self.vis[fr], self.vmask[fr] = pad, m
        self.d = next(iter(self.q.values())).shape[-1]
        self.qv_layers_all = getattr(self, "qv_layers", None)

    def set_q_layer(self, q_layer):
        ql = self.meta["q_layers"]
        self.q_layer = self.meta["num_layers"] // 2 if q_layer == -1 else q_layer
        self.qi = ql.index(min(ql, key=lambda x: abs(x - self.q_layer)))

    def qstate(self, qid):
        return self.q[qid][self.qi] if self.keep_all_q else self.q[qid]

    def qvstate(self, qid):
        return self.qv[qid] if self.qv_idx is None else self.qv[qid][:, self.qv_idx]

    def qtstate(self, qid):
        return self.qt[qid] if self.qv_idx is None else self.qt[qid][self.qv_idx]


def answer_mask(r, vocab):
    m = torch.ones(len(vocab), dtype=torch.bool)
    if r.get("options"):
        m[:] = False
        for o in r["options"]:
            if o in vocab:
                m[vocab.index(o)] = True
    elif r["suffix"].startswith("Answer yes or no"):
        m[:] = False
        m[vocab.index("yes")] = True
        m[vocab.index("no")] = True
    return m


def batches(recs_by_frame, frames, fpb, shuffle, rng):
    fr = list(frames)
    if shuffle:
        rng.shuffle(fr)
    for i in range(0, len(fr), fpb):
        yield fr[i:i + fpb]


def run_head(model, head, store, recs_by_frame, fb, vocab, dev, drop_view=0.0, rng=None):
    recs = [r for f in fb for r in recs_by_frame[f]]
    y = torch.tensor([vocab.index(r["answer"]) for r in recs], device=dev)
    am = torch.stack([answer_mask(r, vocab) for r in recs]).to(dev)
    qs = [store.qstate(r["qid"]) for r in recs]
    li = getattr(store, "flag_li", None)
    if li is not None and store.use_flag:  # flagged failure: question state read without the failed views
        qs = [store.qv_flag[r["qid"]][li] if r["qid"] in store.qv_flag else q for r, q in zip(recs, qs)]
    qraw = torch.stack(qs).to(dev).float()
    if head.startswith("PROBE") or head == "BLIND":
        return model(qraw, am), y
    if head in QV_HEADS:
        xs = [store.qvstate(r["qid"]) for r in recs]
        K = max(x.shape[0] for x in xs) - 2
        X = torch.zeros(len(xs), K + 2, xs[0].shape[1], xs[0].shape[2], dtype=torch.float16)
        km = torch.zeros(len(xs), K, dtype=torch.bool)
        for i, x in enumerate(xs):
            k = x.shape[0] - 2
            X[i, :k + 1] = x[:k + 1]
            X[i, K + 1] = x[k + 1]
            km[i, :k] = True
            r = recs[i]
            for kd in store.kdead.get(r["frame"], []):
                km[i, kd] = False
            if store.use_flag and r["qid"] in store.qv_flag:
                fl = store.qv_flag[r["qid"]]
                X[i, 0] = fl if store.qv_idx is None else fl[store.qv_idx]
            if drop_view > 0 and rng is not None and rng.random() < drop_view:
                km[i, rng.randrange(k)] = False
        if head == "BLIND_V":
            X[:, 0] = X[:, K + 1]
        elif head == "BLIND_T":
            X[:, 0] = torch.stack([store.qtstate(r["qid"]) for r in recs]).to(X.dtype)
        return model(X.to(dev).float(), km.to(dev), am), y
    K = max(store.vis[f].shape[0] for f in fb)
    N = max(store.vis[f].shape[1] for f in fb)
    V = torch.zeros(len(fb), K, N, store.d, dtype=torch.float16)
    M = torch.zeros(len(fb), K, N, dtype=torch.bool)
    for i, f in enumerate(fb):
        v, m = store.vis[f], store.vmask[f]
        V[i, :v.shape[0], :v.shape[1]] = v
        M[i, :m.shape[0], :m.shape[1]] = m
        if drop_view > 0 and rng is not None and rng.random() < drop_view:
            M[i, rng.randrange(v.shape[0])] = False
    V, M = V.to(dev).float(), M.to(dev)
    Vh = model.proj.v(V)  # project once per frame
    fidx = torch.tensor([i for i, f in enumerate(fb) for _ in recs_by_frame[f]], device=dev)
    q = model.proj.q(qraw)
    out = model(Vh[fidx], M[fidx], q, am)  # absent views are handled inside the heads
    return out, y


def split_frames(base, train_frac, seed):
    splits = dict(base)
    if train_frac < 1:
        fr = sorted({r["frame"] for r in base["train"]})
        random.Random(seed).shuffle(fr)
        keep = set(fr[: int(len(fr) * train_frac)])
        splits["train"] = [r for r in base["train"] if r["frame"] in keep]
    by = {s: {} for s in splits}
    for s, rs in splits.items():
        for r in rs:
            by[s].setdefault(r["frame"], []).append(r)
    return by


def main():
    """One run from the command line, or with --configs a JSON list of argument overrides (head, seed, tag, qv_sel,
    q_layer, train_frac, ...) that are trained one after another on features loaded once."""
    a = get_args()
    dev = "cuda"
    vocab = json.load(open(f"{a.data}/{a.ds}_vocab.json"))
    base = {s: load_jsonl(f"{a.data}/{a.ds}_{s}.jsonl") for s in ["train", "val", "test"]}
    multi = bool(a.configs)
    runs = []
    for c in (json.load(open(a.configs)) if multi else [{}]):
        b = argparse.Namespace(**{**vars(a), **c})
        if b.head in QV_HEADS and not b.qv_feat:
            b.qv_feat = b.feat + "_v"
        b.tag = b.tag or f"{b.ds}_{b.head}_s{b.seed}"
        if multi and os.path.exists(f"{b.out}/{b.tag}/metrics.json"):
            continue
        runs.append(b)
    if not runs:
        return
    srcs = {"text" if b.head == "BLIND" else b.q_source for b in runs}
    assert len(srcs) == 1 and len({b.vis_layer for b in runs}) == 1
    need_vis = any(b.head in ("VFR", "FLAT") for b in runs)
    qv_feat = next((b.qv_feat for b in runs if b.head in QV_HEADS), "")
    if multi:
        by_full = split_frames(base, 1.0, 0)
    else:
        by_full = split_frames(base, a.train_frac, a.seed)
    qids = {r["qid"] for s in by_full for rs in by_full[s].values() for r in rs}
    frames_all = sorted({f for s in by_full for f in by_full[s]})
    t0 = time.time()
    need_qt = any(b.head == "BLIND_T" for b in runs)
    store = Store(a.feat, frames_all, a.vis_layer, a.q_layer, srcs.pop(), qids, need_vis, qv_feat, "" if multi else a.qv_sel, keep_all_q=multi,
                  need_qt=need_qt)
    print(f"loaded {len(frames_all)} frames in {time.time() - t0:.0f}s, d={store.d}, vis_layer={store.vis_layer}", flush=True)
    for b in runs:
        print(f"== {b.tag}", flush=True)
        train_eval(b, store, vocab, base, dev, multi)


def train_eval(a, store, vocab, base, dev, multi):
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    by = split_frames(base, a.train_frac, a.seed)
    if multi:
        store.set_q_layer(a.q_layer)
        store.qv_idx = [store.qv_layers_all.index(int(x)) for x in a.qv_sel.split(",")] if a.qv_sel else None
    qv_layers = ([int(x) for x in a.qv_sel.split(",")] if a.qv_sel else store.qv_layers_all) if multi else getattr(store, "qv_layers", None)
    ops = tuple(a.ops.split(","))
    if a.head == "VFR":
        model = VFR(store.d, vocab, h=a.hid, ops=ops)
    elif a.head == "FLAT":
        model = FLAT(store.d, vocab, h=a.hid)
    elif a.head == "PROBE_LIN" or a.head == "BLIND":
        model = PROBE(store.d, vocab, hidden=0)
    elif a.head == "PROBE_MLP":
        model = PROBE(store.d, vocab, hidden=2 * a.hid)
    elif a.head in QV_HEADS:
        model = VSR(store.d, vocab, len(qv_layers), h=a.hid, ops=ops, **QV_HEADS[a.head])
    model = model.to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((len(by["train"]) + a.frames_per_batch - 1) // a.frames_per_batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    rng = random.Random(a.seed)

    def evaluate(split):
        model.eval()
        outs, ys, qq = [], [], []
        with torch.no_grad():
            for fb in batches(by[split], sorted(by[split]), 32, False, rng):
                o, y = run_head(model, a.head, store, by[split], fb, vocab, dev)
                outs.append(o.cpu()); ys.append(y.cpu())
                qq += [r["qid"] for f in fb for r in by[split][f]]
        return torch.cat(outs).numpy(), torch.cat(ys).numpy(), qq

    best, best_state, hist = -1, None, []
    t0 = time.time()
    peak = 0
    torch.cuda.reset_peak_memory_stats()
    for ep in range(a.epochs):
        model.train()
        tl, nb = 0.0, 0
        for fb in batches(by["train"], sorted(by["train"]), a.frames_per_batch, True, rng):
            o, y = run_head(model, a.head, store, by["train"], fb, vocab, dev, a.drop_view, rng)
            loss = F.nll_loss(o, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item(); nb += 1
        lv, yv, _ = evaluate("val")
        acc = float((lv.argmax(1) == yv).mean())
        hist.append({"epoch": ep, "train_loss": tl / nb, "val_acc": acc})
        print(f"ep {ep} loss {tl / nb:.4f} val_acc {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    model.load_state_dict(best_state)
    lv, yv, qv = evaluate("val")
    T = fit_temperature(lv, yv)
    t1 = time.time()
    lt, yt, qt = evaluate("test")
    test_time = time.time() - t1
    res = {"head": a.head, "ds": a.ds, "ops": a.ops, "seed": a.seed, "params": n_par, "vis_layer": store.vis_layer, "q_layer": store.q_layer,
           "q_source": a.q_source, "train_frac": a.train_frac, "drop_view": a.drop_view, "hid": a.hid, "qv_sel": a.qv_sel,
           "qv_layers": qv_layers, "T": T, "train_time_s": train_time,
           "test_time_s": test_time, "n_test": len(yt), "peak_mem_gb": peak, "hist": hist,
           "val": all_metrics(probs(lv, T), yv), "test": all_metrics(probs(lt, T), yt), "test_uncal": all_metrics(probs(lt, 1.0), yt)}
    tag = a.tag or f"{a.ds}_{a.head}_s{a.seed}"
    od = f"{a.out}/{tag}"
    os.makedirs(od, exist_ok=True)
    json.dump(res, open(f"{od}/metrics.json", "w"), indent=1)
    np.savez_compressed(f"{od}/test_pred.npz", logp=lt.astype(np.float32), y=yt, qid=np.array(qt), T=T)
    np.savez_compressed(f"{od}/val_pred.npz", logp=lv.astype(np.float32), y=yv, qid=np.array(qv))
    torch.save(model.state_dict(), f"{od}/head.pt")
    print(json.dumps({k: res[k] for k in ["head", "ds", "params", "T", "test"]}), flush=True)


if __name__ == "__main__":
    main()
