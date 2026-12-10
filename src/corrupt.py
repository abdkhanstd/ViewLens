"""Corrupted copies of the test-frame images for the robustness study.

Corruption types follow the taxonomy of DriveBench (weather, lighting, motion, sensor failure); the image
operations below are our own implementations with one fixed, moderate severity:
  fog       blend toward a bright haze whose density decreases toward the bottom of the image
  rain      slanted light streaks plus slight blur and contrast loss
  snow      bright flakes of random size plus a whitening veil
  dark      gamma darkening (gamma 2.5, gain 0.6) with additive sensor noise
  blur      horizontal motion blur, 15-pixel kernel
  crash1    one randomly chosen camera returns a black image (camera failure)
  crash2    two randomly chosen cameras return black images
  foreign1  one randomly chosen camera returns the image of the same camera from another scene (misrouted or stale feed)
  perm      the images are permuted over the camera slots by a random derangement while the camera labels stay in place
            (attribution check: does the attribution follow the image content or the camera label); perm.json records,
            per frame, the source camera of every slot
Severity: fog, dark and blur accept a suffix -1 (light) or -3 (strong); without suffix the moderate level 2 is used.
The random draws use a seed derived from the frame id, so every method sees identical inputs.
usage: python corrupt.py <frames.jsonl> <img_root> <out_root> <frame_list.json> [types]
"""
import json, os, sys, zlib
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageFilter

TYPES = ["fog", "rain", "snow", "dark", "blur", "crash1", "crash2", "foreign1"]


def rng_for(key):
    return np.random.default_rng(zlib.crc32(key.encode()))


def fog(a, r, sev=2):
    h, w, _ = a.shape
    dens = np.linspace(0.65, 0.25, h)[:, None, None] * {1: 0.5, 2: 1.0, 3: 1.35}[sev]
    noise = np.array(Image.fromarray((r.random((h // 16, w // 16)) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)) / 255.0
    d = np.clip(dens * (0.8 + 0.4 * noise[..., None]), 0, 1)
    return a * (1 - d) + 225 * d


def rain(a, r, sev=2):
    h, w, _ = a.shape
    layer = np.zeros((h, w), np.float32)
    n = int(h * w / 600)
    xs, ys = r.integers(0, w, n), r.integers(0, h, n)
    ln = r.integers(10, 25, n)
    for x, y, l in zip(xs, ys, ln):
        for t in range(l):
            xx, yy = x + t // 3, y + t
            if 0 <= xx < w and 0 <= yy < h:
                layer[yy, xx] = 1.0
    layer = np.array(Image.fromarray((layer * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))) / 255.0
    out = a * 0.8 + 30
    return out * (1 - 0.6 * layer[..., None]) + 200 * 0.6 * layer[..., None]


def snow(a, r, sev=2):
    h, w, _ = a.shape
    layer = np.zeros((h, w), np.float32)
    n = int(h * w / 250)
    xs, ys = r.integers(0, w, n), r.integers(0, h, n)
    rad = r.integers(1, 4, n)
    for x, y, s in zip(xs, ys, rad):
        layer[max(0, y - s):y + s, max(0, x - s):x + s] = 1.0
    layer = np.array(Image.fromarray((layer * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))) / 255.0
    out = a * 0.75 + 255 * 0.2
    return out * (1 - layer[..., None]) + 250 * layer[..., None]


def dark(a, r, sev=2):
    g, gain, sd = {1: (1.8, 0.8, 4), 2: (2.5, 0.6, 6), 3: (3.2, 0.45, 8)}[sev]
    out = 255 * gain * (a / 255.0) ** g
    return out + r.normal(0, sd, a.shape)


def blur(a, r, sev=2):
    k = {1: 7, 2: 15, 3: 25}[sev]
    pad = np.pad(a, ((0, 0), (k // 2, k // 2), (0, 0)), mode="edge")
    c = np.cumsum(pad, axis=1, dtype=np.float64)
    c = np.concatenate([np.zeros_like(c[:, :1]), c], 1)
    return (c[:, k:] - c[:, :-k]) / k


OPS = {"fog": fog, "rain": rain, "snow": snow, "dark": dark, "blur": blur}


def split_sev(t):
    return (t.split("-")[0], int(t.split("-")[1])) if "-" in t else (t, 2)


def work(args):
    fr, img_root, out_root, types, extra = args
    views = fr["views"]
    for t in types:
        r = rng_for(fr["frame"] + t)
        dead = set()
        if t.startswith("crash"):
            dead = set(r.choice(len(views), int(t[-1]), replace=False).tolist())
        if t.startswith("foreign"):
            dead = {extra["foreign"][fr["frame"]][0]}
        for i, (name, rel) in enumerate(views):
            dst = os.path.join(out_root, t, rel)
            if os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            im = Image.open(os.path.join(img_root, rel)).convert("RGB")
            if t.startswith("crash"):
                out = Image.new("RGB", im.size) if i in dead else im
            elif t.startswith("foreign"):
                out = Image.open(os.path.join(img_root, extra["foreign"][fr["frame"]][1])).convert("RGB") if i in dead else im
            elif t == "perm":
                out = Image.open(os.path.join(img_root, views[extra["perm"][fr["frame"]][i]][1])).convert("RGB")
            else:
                base, sev = split_sev(t)
                a = np.asarray(im).astype(np.float32)
                out = Image.fromarray(np.clip(OPS[base](a, rng_for(fr["frame"] + t + name), sev), 0, 255).astype(np.uint8))
            out.save(dst, quality=92)
    return 1


if __name__ == "__main__":
    frames_p, img_root, out_root, flist = sys.argv[1:5]
    types = sys.argv[5].split(",") if len(sys.argv) > 5 else TYPES
    keep = set(json.load(open(flist)))
    frames = [json.loads(l) for l in open(frames_p)]
    frames = [f for f in frames if f["frame"] in keep]
    # record which cameras fail in the crash settings (used to evaluate the flagged-failure variant)
    for t in [t for t in types if t.startswith("crash")]:
        dead = {f["frame"]: [f["views"][i][0] for i in sorted(rng_for(f["frame"] + t).choice(len(f["views"]), int(t[-1]), replace=False).tolist())] for f in frames}
        os.makedirs(os.path.join(out_root, t), exist_ok=True)
        json.dump(dead, open(os.path.join(out_root, t, "dead_views.json"), "w"))
    extra = {}
    if any(t.startswith("foreign") for t in types):
        # one failed camera per frame; it shows the same camera of a random frame from another scene
        by_scene = {}
        for f in frames:
            by_scene.setdefault(f.get("scene", f["frame"]), []).append(f)
        extra["foreign"] = {}
        for f in frames:
            r = rng_for(f["frame"] + "foreign")
            i = int(r.integers(len(f["views"])))
            others = [g for g in frames if g.get("scene", g["frame"]) != f.get("scene", f["frame"]) and len(g["views"]) == len(f["views"])]
            g = others[int(r.integers(len(others)))]
            extra["foreign"][f["frame"]] = (i, g["views"][i][1])
        for t in [t for t in types if t.startswith("foreign")]:
            os.makedirs(os.path.join(out_root, t), exist_ok=True)
            json.dump({k: [next(f for f in frames if f["frame"] == k)["views"][v[0]][0]] for k, v in extra["foreign"].items()},
                      open(os.path.join(out_root, t, "dead_views.json"), "w"))
    if "perm" in types:
        # a random derangement of the camera slots per frame: slot k shows the image of camera perm[k] != k
        extra["perm"] = {}
        for f in frames:
            r, K = rng_for(f["frame"] + "perm"), len(f["views"])
            while True:
                pm = r.permutation(K).tolist()
                if all(pm[k] != k for k in range(K)):
                    break
            extra["perm"][f["frame"]] = pm
        os.makedirs(os.path.join(out_root, "perm"), exist_ok=True)
        json.dump(extra["perm"], open(os.path.join(out_root, "perm", "perm.json"), "w"))
    with Pool(24) as p:
        n = sum(p.map(work, [(f, img_root, out_root, types, extra) for f in frames], chunksize=8))
    print("frames", n, "types", types)
