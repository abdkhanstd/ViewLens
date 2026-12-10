"""Run a frozen Qwen2.5-VL model over multi-view driving frames and store what the readout heads need.

For every frame the camera views are encoded once (shared image prefix, kept in the key-value cache).
Every question of the frame is then appended to the cached prefix. Questions of equal token length are
batched, so no padding enters the computation and results equal one-question-at-a-time inference.

Stored per frame (frames/<frame>.pt):
  vis[l]     visual-token hidden states at decoder layer l (l=0 is the projected vision-encoder output), fp16
  view_len   number of visual tokens per view
Stored per frame (q/<frame>.pt):
  qids, qlast[nq, nLq, d]  hidden state of the last prompt token (before the answer) at layers Lq
  qtext[nq, nLq, d]        the same for a text-only prompt (no images), for the input-information ablation
  cand_logp[nq, V]         zero-shot log-probability of each answer candidate's first token (closed vocabulary)
  gen                      greedy zero-shot answer (test split only)
"""
import argparse, json, os, time, math
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache

LETTERS = "ABCDEFGH"
PRETTY = {"CAM_FRONT_LEFT": "Front-left camera", "CAM_FRONT": "Front camera", "CAM_FRONT_RIGHT": "Front-right camera",
          "CAM_BACK_LEFT": "Back-left camera", "CAM_BACK": "Back camera", "CAM_BACK_RIGHT": "Back-right camera",
          "FRONT": "Front camera", "BACK_LEFT": "Back-left camera", "BACK_RIGHT": "Back-right camera", "BEV": "LiDAR bird's-eye view"}


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--questions", nargs="+", required=True)
    ap.add_argument("--vocab", nargs="+", required=True, help="dataset:vocab.json pairs")
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vis_layers", default="0,mid")
    ap.add_argument("--q_every", type=int, default=3)
    ap.add_argument("--img_w", type=int, default=448)
    ap.add_argument("--img_h", type=int, default=252)
    ap.add_argument("--bev", type=int, default=252)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--gen_splits", default="test")
    ap.add_argument("--gen_tokens", type=int, default=4)
    ap.add_argument("--max_batch", type=int, default=24)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lora", default="", help="LoRA adapter to merge (LoRA baseline evaluation)")
    ap.add_argument("--no_vis", action="store_true", help="store only answer scores (no hidden states)")
    ap.add_argument("--view_states", default="", help="layers, e.g. 21,24,27,30,33: store view-isolated question states only")
    ap.add_argument("--view_rows", type=int, default=64, help="rows per suffix batch in --view_states mode")
    ap.add_argument("--both", action="store_true", help="with --view_states, also store the standard question states")
    ap.add_argument("--no_text", action="store_true", help="skip the text-only pass (qtext is not stored)")
    ap.add_argument("--reverse", action="store_true",
                    help="helper for a running shard: process its frames from the end and stop at the first finished frame")
    ap.add_argument("--dead", default="", help="json frame -> failed camera names; adds one row 'all views except the failed ones' (states_flag)")
    return ap.parse_args()


def view_states(model, legacy, rope, P, S, ids_q, masks, layers, dev, rows):
    """Re-read the cached image prefix once per attention mask.
    ids_q [B, S] question tokens, masks [R, P] prefix masks (1 keep, 0 hide). returns [B, R, len(layers), d]."""
    B, R = ids_q.shape[0], masks.shape[0]
    out = torch.empty(B * R, len(layers), model.config.text_config.hidden_size if hasattr(model.config, "text_config") else model.config.hidden_size, dtype=torch.float16)
    ids_all = ids_q.repeat_interleave(R, 0)  # row b*R + r
    m_all = masks.repeat(B, 1)
    for c0 in range(0, B * R, rows):
        n = min(rows, B * R - c0)
        cache = cache_from(legacy, n)
        am = torch.cat([m_all[c0:c0 + n], torch.ones(n, S, device=dev, dtype=torch.long)], 1)
        pid = text_positions(model, rope, P, S, n, dev)
        with torch.no_grad():
            o = model(input_ids=ids_all[c0:c0 + n], past_key_values=cache, attention_mask=am, position_ids=pid,
                      cache_position=torch.arange(P, P + S, device=dev), use_cache=True, output_hidden_states=True, return_dict=True)
        out[c0:c0 + n] = torch.stack([o.hidden_states[l][:, -1] for l in layers], 1).to(torch.float16).cpu()
        del o, cache
    return out.view(B, R, len(layers), -1)


def text_positions(model, rope, P, S, n, dev):
    """Position ids of S text tokens after a cached prefix of length P. Qwen2.5-VL uses multimodal RoPE (index plus the
    rope delta on all three axes); a language model with plain 1-D RoPE (InternVL) uses the index (rope is None)."""
    if rope is None:
        return torch.arange(P, P + S, device=dev).view(1, S).expand(n, S)
    model.model.rope_deltas = rope
    rd = int(rope.view(-1)[0])
    return (torch.arange(P, P + S, device=dev) + rd).view(1, 1, S).expand(3, n, S)


def image_runs(ids, img_tok):
    """lengths of the contiguous runs of image tokens (one run per image)"""
    m = (ids == img_tok).int().tolist()
    runs, cur = [], 0
    for x in m + [0]:
        if x:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    return runs


def cache_from(legacy, B):
    c = DynamicCache()
    for li, (k, v) in enumerate(legacy):
        c.update(k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous(), li)
    return c


def legacy_of(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return [(cache.key_cache[i], cache.value_cache[i]) for i in range(len(cache.key_cache))]


def main():
    a = parse_args()
    dev = "cuda"
    family = json.load(open(os.path.join(a.model, "config.json"))).get("model_type", "qwen2_5_vl")
    qwen = family.startswith("qwen")
    if qwen:
        proc = AutoProcessor.from_pretrained(a.model, min_pixels=64 * 28 * 28, max_pixels=4096 * 28 * 28)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    else:
        # further model families with a 1-D RoPE language model. Image tokens per 448x252 camera image
        # (tools/count_image_tokens.py): InternVL3 default tiling, two 448x448 tiles and a thumbnail (768); Idefics3 (169)
        # and SmolVLM2 (81) without image splitting; LLaVA-OneVision limited to one 384x384 grid next to the overview (1149)
        from transformers import AutoModelForImageTextToText
        pk = {"do_image_splitting": False} if family in ("idefics3", "smolvlm") else {}
        proc = AutoProcessor.from_pretrained(a.model, **pk)
        model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        if family == "llava_onevision":
            proc.image_processor.image_grid_pinpoints = [[384, 384]]
            model.config.image_grid_pinpoints = [[384, 384]]
            if hasattr(model, "model"):
                model.model.config.image_grid_pinpoints = [[384, 384]]
    tok = proc.tokenizer
    # a chat template that ends the generation prompt without whitespace ("Assistant:") makes the model start its
    # answer with a space-prefixed token, so the zero-shot scores also count the space-prefixed first tokens
    gp = proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "x"}]}], tokenize=False, add_generation_prompt=True)
    space = not gp[-1].isspace()
    if a.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.lora).merge_and_unload().eval()
    L = model.config.text_config.num_hidden_layers if hasattr(model.config, "text_config") else model.config.num_hidden_layers
    vis_layers = sorted({0 if s == "0" else (L // 2 if s == "mid" else (2 * L) // 3 if s == "twothird" else int(s)) for s in a.vis_layers.split(",")})
    q_layers = sorted(set(list(range(a.q_every, L + 1, a.q_every)) + [L // 2, (2 * L) // 3, L]))
    img_tok = getattr(model.config, "image_token_id", None) or model.config.image_token_index
    voc_ = tok.get_vocab()
    if qwen:
        end_ids = {tok.convert_tokens_to_ids("<|im_end|>")}
    else:
        end_ids = {voc_[t] for t in ("<|im_end|>", "<end_of_utterance>", "<|eot_id|>") if t in voc_} | {tok.eos_token_id}

    frames = load_jsonl(a.frames)
    frames = [f for i, f in enumerate(frames) if i % a.nshards == a.shard]
    if a.reverse:
        frames = frames[::-1]
    qs_by_frame = {}
    for p in a.questions:
        ds = os.path.basename(p).split("_")[0] if not os.path.basename(p).startswith("nuscenes_qa") else "nuscenes_qa"
        split = os.path.basename(p).rsplit("_", 1)[1].replace(".jsonl", "")
        for r in load_jsonl(p):
            r["ds"], r["split"] = ds, split
            qs_by_frame.setdefault(r["frame"], []).append(r)
    frames = [f for f in frames if f["frame"] in qs_by_frame]
    n_all = len(frames)
    frames = [f for f in frames if all(os.path.exists(os.path.join(a.img_root, rel)) for _, rel in f["views"])]
    print(f"frames with questions {n_all}, with all images present {len(frames)}", flush=True)
    if a.limit:
        frames = frames[: a.limit]

    # candidate first tokens per dataset (closed vocabulary zero-shot scoring)
    cand = {}
    for pair in a.vocab:
        ds, p = pair.split(":")
        voc = json.load(open(p))
        ids = []
        for ans in voc:
            variants = {ans, ans.capitalize()}
            if space:
                variants |= {" " + v for v in variants}
            ids.append(sorted({tok.encode(v, add_special_tokens=False)[0] for v in variants}))
        cand[ds] = (voc, ids)
    letter_ids = [sorted({tok.encode(v, add_special_tokens=False)[0] for v in ([c, " " + c] if space else [c])}) for c in LETTERS]

    os.makedirs(f"{a.out}/frames", exist_ok=True)
    os.makedirs(f"{a.out}/q", exist_ok=True)
    os.makedirs(f"{a.out}/qv", exist_ok=True)
    meta = {"vis_layers": vis_layers, "q_layers": q_layers, "num_layers": L, "model": a.model, "img": [a.img_w, a.img_h, a.bev]}
    json.dump(meta, open(f"{a.out}/meta.json", "w"))

    dead_map = json.load(open(a.dead)) if a.dead else {}
    t0 = time.time()
    for fi, fr in enumerate(frames):
        done_q, done_qv = (os.path.exists(f"{a.out}/{s}/{fr['frame']}.pt") for s in ("q", "qv"))
        if (a.view_states and done_qv and (done_q or not a.both)) or (not a.view_states and done_q):
            if a.reverse:
                break  # helper mode: the forward worker of this shard has reached this frame
            continue
        imgs, content = [], []
        for name, rel in fr["views"]:
            im = Image.open(os.path.join(a.img_root, rel)).convert("RGB")
            im = im.resize((a.bev, a.bev) if name == "BEV" else (a.img_w, a.img_h), Image.BICUBIC)
            imgs.append(im)
            content += [{"type": "text", "text": f"{PRETTY.get(name, name)}: "}, {"type": "image"}]
        content.append({"type": "text", "text": "QQQSPLIT"})
        if family == "llava_onevision":
            # its chat template moves all images before the text; keep each camera label next to its image instead,
            # in the template's own format
            body = "".join(f"{PRETTY.get(name, name)}: <image>\n" for name, _ in fr["views"])
            full = f"<|im_start|>user {body}QQQSPLIT<|im_end|><|im_start|>assistant\n"
        else:
            full = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        prefix_text, tail = full.split("QQQSPLIT")
        inp = proc(text=[prefix_text], images=imgs, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**inp, use_cache=True, output_hidden_states=True, return_dict=True)
        rope = model.model.rope_deltas.clone() if qwen else None
        P = inp["input_ids"].shape[1]
        pos = (inp["input_ids"][0] == img_tok).nonzero().squeeze(1)
        view_len = (inp["image_grid_thw"].prod(-1) // 4).tolist() if qwen else image_runs(inp["input_ids"][0], img_tok)
        assert len(view_len) == len(fr["views"]) and sum(view_len) == len(pos), (view_len, len(pos))
        vis = {l: out.hidden_states[l][0, pos].to(torch.float16).cpu() for l in vis_layers}
        legacy = [(k.detach(), v.detach()) for k, v in legacy_of(out.past_key_values)]
        del out
        if a.view_states:
            # masks over the prefix: row 0 all views, rows 1..K one view only, row K+1 no view (camera labels and text kept)
            # optional row K+2: all views except the flagged failed cameras
            K = len(view_len)
            names = [v[0] for v in fr["views"]]
            dead = [names.index(v) for v in dead_map.get(fr["frame"], [])]
            masks = torch.ones(K + 2 + (1 if dead else 0), P, device=dev, dtype=torch.long)
            starts = [0] + list(np.cumsum(view_len))
            for k in range(K):
                vp = pos[starts[k]:starts[k + 1]]
                masks[1:k + 1, vp] = 0
                masks[k + 2:K + 2, vp] = 0
                if k in dead:
                    masks[K + 2, vp] = 0
            vl = [int(x) for x in a.view_states.split(",")]
            qs = qs_by_frame[fr["frame"]]
            enc = [tok.encode(r["question"] + " " + r["suffix"] + tail, add_special_tokens=False) for r in qs]
            res = [None] * len(qs)
            groups = {}
            for i, e in enumerate(enc):
                groups.setdefault(len(e), []).append(i)
            for S, idx in groups.items():
                st = view_states(model, legacy, rope, P, S, torch.tensor([enc[i] for i in idx], device=dev), masks, vl, dev, a.view_rows)
                for j, i in enumerate(idx):
                    res[i] = st[j]
            st = torch.stack(res)
            sv = {"qids": [r["qid"] for r in qs], "layers": vl, "views": names, "states": st[:, :K + 2].contiguous()}
            if dead:
                sv.update(states_flag=st[:, K + 2].contiguous(), dead=[names[k] for k in dead])
            torch.save(sv, f"{a.out}/qv/{fr['frame']}.pt")
            if fi % 20 == 0:
                el = time.time() - t0
                print(f"[{a.shard}] {fi + 1}/{len(frames)} frames, {el / (fi + 1):.2f}s/frame, eta {el / (fi + 1) * (len(frames) - fi - 1) / 60:.1f} min", flush=True)
            if not a.both:
                continue
        if not a.no_vis:
            torch.save({"vis": vis, "view_len": view_len, "views": [v[0] for v in fr["views"]]}, f"{a.out}/frames/{fr['frame']}.pt")

        qs = qs_by_frame[fr["frame"]]
        enc = [tok.encode(r["question"] + " " + r["suffix"] + tail, add_special_tokens=False) for r in qs]
        res_last = [None] * len(qs); res_text = [None] * len(qs); res_cand = [None] * len(qs); res_gen = [None] * len(qs)
        groups = {}
        for i, e in enumerate(enc):
            groups.setdefault(len(e), []).append(i)
        for S, idx_all in groups.items():
            for c0 in range(0, len(idx_all), a.max_batch):
                idx = idx_all[c0:c0 + a.max_batch]
                B = len(idx)
                ids = torch.tensor([enc[i] for i in idx], device=dev)
                cache = cache_from(legacy, B)
                # explicit multimodal RoPE positions for text after the images: position = index + rope delta on all 3 axes
                # (passing them avoids the batch-expansion path of transformers 4.57, which breaks for batch > 1)
                rd = int(rope.view(-1)[0]) if qwen else 0
                pid = text_positions(model, rope, P, S, B, dev)
                with torch.no_grad():
                    o = model(input_ids=ids, past_key_values=cache, attention_mask=torch.ones(B, P + S, device=dev, dtype=torch.long), position_ids=pid,
                              cache_position=torch.arange(P, P + S, device=dev), use_cache=True, output_hidden_states=True, return_dict=True)
                hl = torch.stack([o.hidden_states[l][:, -1] for l in q_layers], 1).to(torch.float16).cpu()
                logp = torch.log_softmax(o.logits[:, -1].float(), -1)
                for j, i in enumerate(idx):
                    r = qs[i]
                    res_last[i] = hl[j]
                    if r.get("options"):
                        lp = torch.stack([torch.logsumexp(logp[j, c], 0) for c in letter_ids[: len(r["options"])]]).cpu()
                        voc = cand[r["ds"]][0]
                        full_lp = torch.full((len(voc),), -1e4)
                        for k_, o_ in enumerate(r["options"]):
                            if o_ in voc:
                                full_lp[voc.index(o_)] = lp[k_]
                        res_cand[i] = full_lp
                    else:
                        voc, cids = cand[r["ds"]]
                        res_cand[i] = torch.stack([torch.logsumexp(logp[j, c], 0) for c in cids]).cpu()
                gen_idx = [j for j, i in enumerate(idx) if qs[i]["split"] in a.gen_splits.split(",")]
                if gen_idx and a.gen_tokens > 0:
                    nxt = o.logits[:, -1].argmax(-1)
                    toks = [nxt]
                    pkv = o.past_key_values
                    for t in range(a.gen_tokens - 1):
                        if qwen:
                            model.model.rope_deltas = rope
                        with torch.no_grad():
                            o2 = model(input_ids=nxt[:, None], past_key_values=pkv, attention_mask=torch.ones(B, P + S + t + 1, device=dev, dtype=torch.long),
                                       position_ids=torch.full((3, B, 1) if qwen else (B, 1), P + S + t + rd, device=dev, dtype=torch.long),
                                       cache_position=torch.tensor([P + S + t], device=dev), use_cache=True, return_dict=True)
                        pkv = o2.past_key_values
                        nxt = o2.logits[:, -1].argmax(-1)
                        toks.append(nxt)
                    toks = torch.stack(toks, 1).tolist()
                    for j in gen_idx:
                        tt = toks[j]
                        cut = [k for k, t_ in enumerate(tt) if t_ in end_ids]
                        if cut:
                            tt = tt[: cut[0]]
                        res_gen[idx[j]] = tok.decode(tt).strip()
                del o, cache
        # text-only question encodings (no images) for the input-information ablation
        tenc = []
        for r in qs:
            t_full = proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": r["question"] + " " + r["suffix"]}]}], tokenize=False, add_generation_prompt=True)
            tenc.append(tok.encode(t_full, add_special_tokens=False))
        tg = {}
        for i, e in enumerate(tenc):
            tg.setdefault(len(e), []).append(i)
        for S, idx_all in ({} if a.no_vis or a.no_text else tg).items():
            for c0 in range(0, len(idx_all), 64):
                idx = idx_all[c0:c0 + 64]
                ids = torch.tensor([tenc[i] for i in idx], device=dev)
                if qwen:
                    model.model.rope_deltas = None
                with torch.no_grad():
                    o = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, return_dict=True)
                hl = torch.stack([o.hidden_states[l][:, -1] for l in q_layers], 1).to(torch.float16).cpu()
                for j, i in enumerate(idx):
                    res_text[i] = hl[j]
        torch.save({"qids": [r["qid"] for r in qs], "qlast": torch.stack(res_last),
                    "qtext": None if (a.no_vis or a.no_text) else torch.stack(res_text),
                    "cand_logp": [c for c in res_cand], "gen": res_gen}, f"{a.out}/q/{fr['frame']}.pt")

        if a.selftest and fi == 0:
            # check: cached two-stage pass equals one full pass for the first question
            r = qs[0]
            inp2 = proc(text=[prefix_text + r["question"] + " " + r["suffix"] + tail], images=imgs, return_tensors="pt").to(dev)
            if qwen:
                model.model.rope_deltas = None
            with torch.no_grad():
                o = model(**inp2, output_hidden_states=True, return_dict=True)
            ref = o.hidden_states[q_layers[-1]][0, -1].float().cpu()
            got = res_last[0][-1].float()
            print("SELFTEST cos", torch.nn.functional.cosine_similarity(ref, got, 0).item(), "rel err", ((ref - got).norm() / ref.norm()).item(), flush=True)
        if fi % 20 == 0:
            el = time.time() - t0
            print(f"[{a.shard}] {fi + 1}/{len(frames)} frames, {el / (fi + 1):.2f}s/frame, eta {el / (fi + 1) * (len(frames) - fi - 1) / 60:.1f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
