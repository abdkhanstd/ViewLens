"""Inference cost on one GPU, measured per frame on test frames:
  proc_s     image preprocessing on the CPU (processor)
  prefix_s   model pass over the image prefix (system prompt, camera labels, image tokens), KV cache kept
  one_s      standard question pass: every question of the frame once against the cached prefix (one reading)
  views_s    ViewLens question passes: every question under K+2 prefix masks (joint, one per camera, blank)
  head_s     ViewLens head on the stored states; probe_s the MLP probe
Both question modes keep their hidden states on the GPU, use the same batching (questions of equal length together,
at most --rows rows per call) and are each run twice per frame; the faster run is kept to reduce the effect of other
jobs on a shared GPU. Token counts per frame are reported as well.
usage: python latency.py --model <dir> --frames <frames.jsonl> --questions <q.jsonl> --vocab <vocab.json> --n 40 --out <json>"""
import argparse, json, os, sys, time
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(__file__))
from extract import PRETTY, load_jsonl, legacy_of, cache_from
from heads import VSR, PROBE

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--frames", required=True)
ap.add_argument("--questions", required=True)
ap.add_argument("--vocab", required=True)
ap.add_argument("--img_root", default="data/img")
ap.add_argument("--layers", default="21,24,27,30,33")
ap.add_argument("--rows", type=int, default=128)
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = "cuda"
proc = AutoProcessor.from_pretrained(a.model, min_pixels=64 * 28 * 28, max_pixels=4096 * 28 * 28)
tok = proc.tokenizer
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
img_tok = model.config.image_token_id
d = model.config.text_config.hidden_size if hasattr(model.config, "text_config") else model.config.hidden_size
vocab = json.load(open(a.vocab))
layers = [int(x) for x in a.layers.split(",")]
qs_by = {}
for r in load_jsonl(a.questions):
    qs_by.setdefault(r["frame"], []).append(r)
frames = [f for f in load_jsonl(a.frames) if f["frame"] in qs_by][: a.n + a.warm]
head = VSR(d, vocab, len(layers), h=256, pool=True).to(dev).eval()
probe = PROBE(d, vocab, hidden=512).to(dev).eval()


def timed(fn, reps=1):
    best, r = 1e9, None
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return r, best


def states(legacy, rope, P, S, ids_q, masks):
    """last-token states at the read layers for every (question, mask) row, kept on the GPU: [B, R, L, d]"""
    B, R = ids_q.shape[0], masks.shape[0]
    rd = int(rope.view(-1)[0])
    ids_all, m_all = ids_q.repeat_interleave(R, 0), masks.repeat(B, 1)
    out = []
    for c0 in range(0, B * R, a.rows):
        n = min(a.rows, B * R - c0)
        cache = cache_from(legacy, n)
        am = torch.cat([m_all[c0:c0 + n], torch.ones(n, S, device=dev, dtype=torch.long)], 1)
        pid = (torch.arange(P, P + S, device=dev) + rd).view(1, 1, S).expand(3, n, S)
        model.model.rope_deltas = rope
        with torch.no_grad():
            o = model(input_ids=ids_all[c0:c0 + n], past_key_values=cache, attention_mask=am, position_ids=pid,
                      cache_position=torch.arange(P, P + S, device=dev), use_cache=True, output_hidden_states=True, return_dict=True)
        out.append(torch.stack([o.hidden_states[l][:, -1] for l in layers], 1))
        del o, cache
    return torch.cat(out).view(B, R, len(layers), -1)


rec = []
for fi, fr in enumerate(frames):
    imgs, content = [], []
    for name, rel in fr["views"]:
        im = Image.open(os.path.join(a.img_root, rel)).convert("RGB")
        imgs.append(im.resize((252, 252) if name == "BEV" else (448, 252), Image.BICUBIC))
        content += [{"type": "text", "text": f"{PRETTY.get(name, name)}: "}, {"type": "image"}]
    content.append({"type": "text", "text": "QQQSPLIT"})
    full = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    prefix_text, tail = full.split("QQQSPLIT")
    t = time.perf_counter()
    inp = proc(text=[prefix_text], images=imgs, return_tensors="pt")
    t_proc = time.perf_counter() - t
    inp = inp.to(dev)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()

    def prefix():
        with torch.no_grad():
            return model(**inp, use_cache=True, return_dict=True)
    out, t_pre = timed(prefix)
    rope = model.model.rope_deltas.clone()
    P = inp["input_ids"].shape[1]
    pos = (inp["input_ids"][0] == img_tok).nonzero().squeeze(1)
    view_len = (inp["image_grid_thw"].prod(-1) // 4).tolist()
    legacy = [(k.detach(), v.detach()) for k, v in legacy_of(out.past_key_values)]
    del out
    mem_prefix = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
    K = len(view_len)
    masks = torch.ones(K + 2, P, device=dev, dtype=torch.long)
    starts = [0] + list(np.cumsum(view_len))
    for k in range(K):
        vp = pos[starts[k]:starts[k + 1]]
        masks[1:k + 1, vp] = 0
        masks[k + 2:K + 2, vp] = 0
    qs = qs_by[fr["frame"]]
    enc = [tok.encode(r["question"] + " " + r["suffix"] + tail, add_special_tokens=False) for r in qs]
    groups = {}
    for i, e in enumerate(enc):
        groups.setdefault(len(e), []).append(i)

    def passes(m):
        return [states(legacy, rope, P, S, torch.tensor([enc[i] for i in idx], device=dev), m) for S, idx in groups.items()]
    torch.cuda.reset_peak_memory_stats()
    st1, t_one = timed(lambda: passes(masks[:1]), 2)
    mem_one = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
    torch.cuda.reset_peak_memory_stats()
    stv, t_view = timed(lambda: passes(masks), 2)
    mem_view = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
    X = torch.cat(stv).float()
    km = torch.ones(X.shape[0], K, dtype=torch.bool, device=dev)
    am = torch.ones(X.shape[0], len(vocab), dtype=torch.bool, device=dev)
    with torch.no_grad():
        _, t_head = timed(lambda: head(X, km, am), 3)
        _, t_probe = timed(lambda: probe(X[:, 0, len(layers) // 2], am), 3)
    del legacy, st1, stv, X
    torch.cuda.empty_cache()
    if fi >= a.warm:
        S_tot = sum(len(e) for e in enc)
        rec.append({"nq": len(qs), "P": P, "S_mean": S_tot / len(qs), "K": K, "tok_standard": P + S_tot, "tok_viewlens": P + (K + 2) * S_tot,
                    "proc_s": t_proc, "prefix_s": t_pre, "one_s": t_one, "views_s": t_view, "head_s": t_head, "probe_s": t_probe,
                    "mem_prefix_gb": mem_prefix, "mem_one_gb": mem_one, "mem_views_gb": mem_view})
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec[-1].items()}), flush=True)

keys = [k for k in rec[0]]
summ = {k: float(np.mean([r[k] for r in rec])) for k in keys}
nq = sum(r["nq"] for r in rec)
for k in ("one_s", "views_s", "head_s", "probe_s"):
    summ[k.replace("_s", "_ms_per_q")] = 1000 * sum(r[k] for r in rec) / nq
summ["frame_standard_s"] = summ["prefix_s"] + summ["one_s"] + summ["probe_s"]
summ["frame_viewlens_s"] = summ["prefix_s"] + summ["views_s"] + summ["head_s"]
summ["gpu"] = torch.cuda.get_device_name(0)
summ["n_frames"] = len(rec)
json.dump({"summary": summ, "frames": rec}, open(a.out, "w"), indent=1)
print(json.dumps(summ, indent=1))
