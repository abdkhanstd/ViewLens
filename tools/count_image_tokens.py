"""Image tokens per view for each backbone, with the processor set up as in extract.py (CPU only, no model weights).
usage: python count_image_tokens.py <model_dir> [<model_dir> ...]"""
import sys, json, os
from PIL import Image
from transformers import AutoProcessor

for m in sys.argv[1:]:
    family = json.load(open(os.path.join(m, "config.json"))).get("model_type", "qwen2_5_vl")
    if family.startswith("qwen"):
        proc = AutoProcessor.from_pretrained(m, min_pixels=64 * 28 * 28, max_pixels=4096 * 28 * 28)
    else:
        pk = {"do_image_splitting": False} if family in ("idefics3", "smolvlm") else {}
        proc = AutoProcessor.from_pretrained(m, **pk)
        if family == "llava_onevision":
            proc.image_processor.image_grid_pinpoints = [[384, 384]]
    cfg = json.load(open(os.path.join(m, "config.json")))
    img_tok = cfg.get("image_token_id", cfg.get("image_token_index"))
    res = {}
    for name, size in (("camera", (448, 252)), ("bev", (252, 252))):
        im = Image.new("RGB", size, (120, 120, 120))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "x"}]}]
        if family == "llava_onevision":
            text = "<|im_start|>user <image>\nx<|im_end|><|im_start|>assistant\n"
        else:
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = proc(text=[text], images=[im], return_tensors="pt")["input_ids"][0].tolist()
        res[name] = sum(1 for t in ids if t == img_tok)
    print(os.path.basename(m.rstrip("/")), family, res, flush=True)
