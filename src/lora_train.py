"""LoRA fine-tuning baseline: same frozen backbone, same images, prompts and training questions as the heads.

Each training sequence holds the camera views of one frame followed by up to --qa_per_seq question-answer
turns (multi-turn packing). The loss covers the answer tokens only. Answers use the format the zero-shot
model is scored on (option letter for multiple-choice questions, the answer word otherwise).
"""
import argparse, json, math, os, random, time
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from extract import PRETTY, load_jsonl

LETTERS = "ABCDEFGH"


def answer_text(r):
    if r.get("options"):
        return LETTERS[r["options"].index(r["answer"])]
    return r["answer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--qa_per_seq", type=int, default=12)
    ap.add_argument("--img_w", type=int, default=448)
    ap.add_argument("--img_h", type=int, default=252)
    ap.add_argument("--bev", type=int, default=252)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=64 * 28 * 28, max_pixels=4096 * 28 * 28)
    tok = proc.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                     target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, cfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("trainable params", n_tr, flush=True)

    frames = {f["frame"]: f for f in load_jsonl(a.frames)}
    recs = load_jsonl(f"{a.data}/{a.ds}_train.jsonl")
    by = {}
    for r in recs:
        by.setdefault(r["frame"], []).append(r)
    seqs = []
    for f, rs in by.items():
        rs = rs[:]
        random.shuffle(rs)
        for i in range(0, len(rs), a.qa_per_seq):
            seqs.append((f, rs[i:i + a.qa_per_seq]))
    random.shuffle(seqs)
    n_steps = int(len(seqs) * a.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    warm = max(1, int(0.03 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
    accum = 4
    model.train()
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    run = 0.0
    for step in range(n_steps):
        f, rs = seqs[step % len(seqs)]
        fr = frames[f]
        imgs, content = [], []
        for name, rel in fr["views"]:
            im = Image.open(os.path.join(a.img_root, rel)).convert("RGB")
            im = im.resize((a.bev, a.bev) if name == "BEV" else (a.img_w, a.img_h), Image.BICUBIC)
            imgs.append(im)
            content += [{"type": "text", "text": f"{PRETTY.get(name, name)}: "}, {"type": "image"}]
        msgs = []
        for j, r in enumerate(rs):
            c = (content if j == 0 else []) + [{"type": "text", "text": r["question"] + " " + r["suffix"]}]
            msgs += [{"role": "user", "content": c}, {"role": "assistant", "content": [{"type": "text", "text": answer_text(r)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        inp = proc(text=[text], images=imgs, return_tensors="pt").to(dev)
        ids = inp["input_ids"][0]
        labels = torch.full_like(ids, -100)
        # supervise tokens between each "<|im_start|>assistant\n" and the following "<|im_end|>" (inclusive)
        start = tok.convert_tokens_to_ids("<|im_start|>")
        end = tok.convert_tokens_to_ids("<|im_end|>")
        asst = tok.encode("assistant", add_special_tokens=False)
        i = 0
        L = len(ids)
        while i < L:
            if ids[i] == start and ids[i + 1:i + 1 + len(asst)].tolist() == asst:
                k = i + 1 + len(asst) + 1  # skip newline
                while k < L and ids[k] != end:
                    labels[k] = ids[k]; k += 1
                if k < L:
                    labels[k] = ids[k]
                i = k
            i += 1
        out = model(**inp, labels=labels[None])
        (out.loss / accum).backward()
        run = 0.98 * run + 0.02 * out.loss.item() if step else out.loss.item()
        if (step + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); opt.zero_grad()
        sched.step()
        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step}/{n_steps} loss {run:.4f} {el / (step + 1):.2f}s/step eta {(n_steps - step) * el / (step + 1) / 60:.0f} min", flush=True)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    json.dump({"trainable_params": n_tr, "train_time_s": time.time() - t0, "steps": n_steps, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
               "rank": a.rank, "lr": a.lr, "epochs": a.epochs, "qa_per_seq": a.qa_per_seq}, open(f"{a.out}/train_info.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
