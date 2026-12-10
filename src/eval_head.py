"""Evaluate trained heads on the test split of another feature set (e.g. corrupted images), optionally with
flagged camera failures, and compute per-view attributions. The features are loaded once for all runs.

--runs <dirs>              trained run dirs (metrics.json and head.pt); results go to <out>/<run name>/
--dead <dead_views.json>   additionally evaluate with the listed views flagged as failed (the vehicle knows the camera
                           failed): FLAT and VFR mask the views' tokens, the view-state heads drop the views' rows and
                           read the joint row computed without them; results go to <out>_flag/<run name>/
--flag_query               with --dead, the probes and token attention also read the question state computed without the
                           failed views (the stored 'all views except the failed ones' row) when their question layer is
                           among the stored view-state layers; without it the probes are skipped in the flagged variant
--attrib                   writes per-question view scores (pred.npz):
    occ   leave-one-view-out occlusion: drop in log-probability of the predicted answer when view k is removed
    nat   (VFR only) native evidence: NOR p_v for yes/no, expected per-view count for counts, MIX alpha otherwise
"""
import argparse, json, os
import numpy as np
import torch
from heads import VFR, FLAT, PROBE, VSR
from metrics import probs, all_metrics
from train_head import Store, load_jsonl, run_head, answer_mask, QV_HEADS


def build(m, store, vocab):
    head = m["head"]
    if head in QV_HEADS:
        return VSR(store.d, vocab, len(store.qv_layers), h=m.get("hid", 256), ops=tuple(m["ops"].split(",")), **QV_HEADS[head])
    if head == "VFR":
        return VFR(store.d, vocab, h=m.get("hid", 256), ops=tuple(m["ops"].split(",")))
    if head == "FLAT":
        return FLAT(store.d, vocab, h=m.get("hid", 256))
    return PROBE(store.d, vocab, hidden=0 if head in ("PROBE_LIN", "BLIND") else 512)


def evaluate(model, head, store, by, vocab, dev, attrib):
    outs, ys, qq, occ, nat = [], [], [], [], []
    frames = sorted(by)
    with torch.no_grad():
        for i in range(0, len(frames), 32):
            fb = frames[i:i + 32]
            o, y = run_head(model, head, store, by, fb, vocab, dev)
            outs.append(o.cpu()); ys.append(y.cpu())
            qq += [r["qid"] for f in fb for r in by[f]]
            if not attrib:
                continue
            pred = o.argmax(1)
            base = o.gather(1, pred[:, None])[:, 0]
            if head in ("VFR", "FLAT"):
                K = max(store.vmask[f].shape[0] for f in fb)
                d = torch.zeros(len(pred), K)
                for k in range(K):
                    saved = {f: store.vmask[f].clone() for f in fb}
                    for f in fb:
                        if k < store.vmask[f].shape[0]:
                            store.vmask[f][k] = False
                    ok, _ = run_head(model, head, store, by, fb, vocab, dev)
                    d[:, k] = (base - ok.gather(1, pred[:, None])[:, 0]).cpu()
                    for f in fb:
                        store.vmask[f] = saved[f]
                occ.append(d)
                if head == "VFR":
                    nat.append(native_scores(model, store, by, fb, vocab, dev))
            elif head in QV_HEADS:
                # leave-one-view-out on the view rows (the joint row is unchanged)
                K = max(len(store.qv_views[f]) for f in fb)
                d = torch.zeros(len(pred), K)
                saved = {f: list(store.kdead.get(f, [])) for f in fb}
                for k in range(K):
                    for f in fb:
                        store.kdead[f] = saved[f] + ([k] if k < len(store.qv_views[f]) else [])
                    ok, _ = run_head(model, head, store, by, fb, vocab, dev)
                    d[:, k] = (base - ok.gather(1, pred[:, None])[:, 0]).cpu()
                for f in fb:
                    store.kdead[f] = saved[f]
                occ.append(d)
    return torch.cat(outs).numpy(), torch.cat(ys).numpy(), qq, occ, nat


def save(od, res, lt, yt, qq, T, occ, nat):
    os.makedirs(od, exist_ok=True)
    json.dump(res, open(f"{od}/metrics.json", "w"), indent=1)
    sv = {"logp": lt.astype(np.float32), "y": yt, "qid": np.array(qq), "T": T}
    if occ:
        sv["occ"] = torch.cat(occ).numpy()
    if nat:
        sv["nat"] = torch.cat(nat).numpy()
    np.savez_compressed(f"{od}/pred.npz", **sv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--dead", default=None)
    ap.add_argument("--attrib", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qv_feat", default="", help="folder with qv/ (default: --feat itself)")
    ap.add_argument("--flag_query", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    ms = {r: json.load(open(f"{r}/metrics.json")) for r in a.runs}
    ms = {r: m for r, m in ms.items() if m["head"] != "BLIND"}  # the text-only probe never sees the images
    runs = [r for r in ms if not os.path.exists(f"{a.out}/{os.path.basename(r)}/metrics.json")
            or (a.dead and not os.path.exists(f"{a.out}_flag/{os.path.basename(r)}/metrics.json"))]
    if not runs:
        return
    m0 = ms[runs[0]]
    ds = m0["ds"]
    assert all(ms[r]["ds"] == ds and ms[r]["q_layer"] == m0["q_layer"] and ms[r]["vis_layer"] == m0["vis_layer"] for r in runs)
    vocab = json.load(open(f"{a.data}/{ds}_vocab.json"))
    recs = load_jsonl(f"{a.data}/{ds}_{a.split}.jsonl")
    by = {}
    for r in recs:
        by.setdefault(r["frame"], []).append(r)
    heads = {ms[r]["head"] for r in runs}
    need_vis = bool(heads & {"VFR", "FLAT"})
    need_qv = bool(heads & set(QV_HEADS)) or bool(a.flag_query and a.dead)
    sels = {ms[r].get("qv_sel", "") for r in runs if ms[r]["head"] in QV_HEADS}
    assert len(sels) <= 1, "one layer selection per call"
    store = Store(a.feat, sorted(by), m0["vis_layer"], m0["q_layer"], m0["q_source"], {r["qid"] for r in recs}, need_vis,
                  (a.qv_feat or a.feat) if need_qv else "", sels.pop() if sels else "")
    by = {f: rs for f, rs in by.items() if all(r["qid"] in store.q for r in rs)}
    models = {}
    for r in runs:
        mod = build(ms[r], store, vocab)
        mod.load_state_dict(torch.load(f"{r}/head.pt", map_location="cpu"))
        models[r] = mod.to(dev).eval()
    variants = [("", None)] + ([("_flag", a.dead)] if a.dead else [])
    for suf, dead_p in variants:
        if dead_p:
            dead = json.load(open(dead_p))
            meta_p = os.path.join(a.data, "maplm_frames.jsonl" if ds == "maplm" else "nus_frames.jsonl")
            names = {json.loads(l)["frame"]: [v[0] for v in json.loads(l)["views"]] for l in open(meta_p)}
            for f in by:
                idx = [names[f].index(v) for v in dead.get(f, [])]
                if need_vis:
                    for k in idx:
                        store.vmask[f][k] = False
                if need_qv:
                    store.kdead[f] = idx
            store.use_flag = True
            if a.flag_query and store.q_layer in (getattr(store, "qv_layers", None) or []):
                store.flag_li = store.qv_layers.index(store.q_layer)
        for r in runs:
            m, head = ms[r], ms[r]["head"]
            if dead_p and head.startswith("PROBE") and getattr(store, "flag_li", None) is None:
                continue  # the probes have no per-view input to mask
            od = f"{a.out}{suf}/{os.path.basename(r)}"
            if os.path.exists(f"{od}/metrics.json"):
                continue
            lt, yt, qq, occ, nat = evaluate(models[r], head, store, by, vocab, dev, a.attrib)
            res = {"run": r, "feat": a.feat, "dead": dead_p, "n": len(yt), "test": all_metrics(probs(lt, m["T"]), yt)}
            save(od, res, lt, yt, qq, m["T"], occ, nat)
            print(os.path.basename(r) + suf, json.dumps({k: round(v, 4) for k, v in res["test"].items() if isinstance(v, float)}), flush=True)


def native_scores(model, store, by, fb, vocab, dev):
    """per-view native evidence of VFR, chosen by the operator that matches the question's answer set."""
    recs = [r for f in fb for r in by[f]]
    K = max(store.vis[f].shape[0] for f in fb)
    N = max(store.vis[f].shape[1] for f in fb)
    V = torch.zeros(len(fb), K, N, store.d)
    M = torch.zeros(len(fb), K, N, dtype=torch.bool)
    for i, f in enumerate(fb):
        v, mm = store.vis[f], store.vmask[f]
        V[i, :v.shape[0], :v.shape[1]] = v.float()
        M[i, :mm.shape[0], :mm.shape[1]] = mm
    V, M = V.to(dev), M.to(dev)
    fidx = torch.tensor([i for i, f in enumerate(fb) for _ in by[f]], device=dev)
    q = model.proj.q(torch.stack([store.qstate(r["qid"]) for r in recs]).to(dev).float())
    am = torch.stack([answer_mask(r, vocab) for r in recs]).to(dev)
    _, parts = model(model.proj.v(V)[fidx], M[fidx], q, am, return_parts=True)
    out = torch.zeros(len(recs), K)
    for j, r in enumerate(recs):
        if r["answer"] in ("yes", "no") and "NOR" in parts:
            out[j] = parts["NOR"][j].cpu()
        elif r["answer"].isdigit() and "SUM" in parts:
            out[j] = parts["SUM"][j].cpu()
        elif "MIX" in parts:
            out[j] = parts["MIX"][j].cpu()
    return out


if __name__ == "__main__":
    main()
