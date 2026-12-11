"""Figure of test samples: one test frame per benchmark, drawn at random with a fixed seed, with three questions of
fixed types, the ground truth and the seed-0 answers of ViewLens and the depth stack with the prior contrast.
For the DriveLM question that names a position, the camera ViewLens relies on most (largest leave-one-view-out
drop of the predicted answer, results/attrib) is framed. Each benchmark sits in a dashed rounded panel, the
grouping style of the method diagram.
usage: python src/sample_figure.py <image_root holding data/img> <out_dir>   (run from the code folder)"""
import json, os, re, sys, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "pdf.fonttype": 42})
IMG_ROOT, OUT = sys.argv[1], sys.argv[2]
DS = [("nuscenes_qa", "NuScenes-QA"), ("drivelm", "DriveLM"), ("maplm", "MAPLM")]
TYPES = {"nuscenes_qa": ["exist", "count", "status"], "drivelm": ["POS", "prediction", "behavior_speed"],
         "maplm": ["LAN", "INT", "SCN"]}
HEADS = [("VSR_POOL", "ViewLens"), ("STACKC", "Depth stack + prior")]
CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
VIEW_NAME = {"CAM_FRONT_LEFT": "Front left", "CAM_FRONT": "Front", "CAM_FRONT_RIGHT": "Front right",
             "CAM_BACK_LEFT": "Back left", "CAM_BACK": "Back", "CAM_BACK_RIGHT": "Back right", "FRONT": "Front",
             "BACK_LEFT": "Back left", "BACK_RIGHT": "Back right", "BEV": "LiDAR BEV"}
POS = re.compile(r"to the (front left|front right|back left|back right|front|back) of the ego car")
OBJ = re.compile(r"<(c\d+),(CAM_[A-Z_]+),([\d.]+),([\d.]+)>")
BLUE, WRONG, TEXT, MUTED = "#257de0", "#b03a2e", "#222222", "#555555"
PANEL_EDGE, PANEL_FILL, PANEL_TITLE = "#8c8c8c", "#f8f8f8", "#333333"   # dashed panel around each benchmark


def kind(d, q):
    t = q["type"]
    if d == "drivelm" and t.startswith("perception") and POS.search(q["question"]):
        return "POS"
    if d == "drivelm" and t.startswith("prediction"):
        return "prediction"
    return t


def pick(d):
    qs = [json.loads(l) for l in open(f"data_proc/{d}_test.jsonl", encoding="utf-8")]
    vocab = json.load(open(f"data_proc/{d}_vocab.json", encoding="utf-8"))
    pred = {}
    for h, _ in HEADS:
        z = np.load(f"results/pred/{d}_{h}_s0.npz")
        pred[h] = {str(q): (int(p), int(y)) for q, p, y in zip(z["qid"], z["logp"].argmax(1), z["y"])}
    by_frame = {}
    for q in qs:
        by_frame.setdefault(q["frame"], []).append(q)
    frames = sorted(by_frame)
    for i in np.random.default_rng(0).permutation(len(frames)):
        f = frames[i]
        rows = []
        for t in TYPES[d]:
            c = [q for q in by_frame[f] if kind(d, q) == t and q["qid"] in pred["VSR_POOL"]]
            if c:
                rows.append(c[0])
        if len(rows) == len(TYPES[d]):
            break
    out = []
    for q in rows:
        r = {"q": q, "type": kind(d, q)}
        for h, _ in HEADS:
            p, y = pred[h][q["qid"]]
            r[h] = (vocab[p], p == y)
        out.append(r)
    score = {h: (sum(pred[h][q["qid"]][0] == pred[h][q["qid"]][1] for q in by_frame[f]), len(by_frame[f]))
             for h, _ in HEADS}
    top = None
    if d == "drivelm":
        z = np.load("results/attrib/drivelm_VSR_POOL_s0/pred.npz")
        occ = {str(q): o for q, o in zip(z["qid"], z["occ"])}
        r = next(r for r in out if r["type"] == "POS")
        top = (CAMS[int(occ[r["q"]["qid"]].argmax())], POS.search(r["q"]["question"]).group(1))
    return f, out, score, top


frames = {}
for fn in ["data_proc/nus_frames.jsonl", "data_proc/maplm_frames.jsonl"]:
    for l in open(fn, encoding="utf-8"):
        r = json.loads(l)
        frames[r["frame"]] = r["views"]

W = 5.15                      # text width of the journal template (372 pt)
LH = 0.118                    # line height of 7 pt text
M = 0.09                      # padding between a panel border and its content
PADT, PADB, GAPB = 0.07, 0.05, 0.08   # top and bottom padding inside a panel, gap between panels
CW = W - 2 * M
COLS = [M, M + 2.46, M + 3.28, M + 4.10]
blocks = []
for d, dn in DS:
    f, rows, score, top = pick(d)
    views = frames[f]
    wrapped = [textwrap.wrap(r["q"]["question"], 56) for r in rows]
    n_lines = sum(len(w) for w in wrapped)
    if d == "maplm":
        img_h, gap = 0.62, 0.05
    else:
        gap = 0.03
        img_h = (CW - 5 * gap) / 6 * 9 / 16
    ph = PADT + 0.16 + 0.12 + img_h + 0.05 + LH + LH * n_lines + (LH + 0.03 if top else 0) + PADB
    blocks.append((d, dn, f, rows, score, top, views, wrapped, img_h, gap, ph))
H = sum(b[-1] for b in blocks) + GAPB * (len(blocks) - 1)
fig = plt.figure(figsize=(W, H))
# one background axes in inches for the dashed panels that group each benchmark
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, W), bg.set_ylim(0, H), bg.axis("off")
y = H


def text(x, yy, s, **k):
    fig.text(x / W, yy / H, s, va="top", **k)


for d, dn, f, rows, score, top, views, wrapped, img_h, gap, ph in blocks:
    lw = 0.9 / 72
    bg.add_patch(FancyBboxPatch((lw, y - ph + lw), W - 2 * lw, ph - 2 * lw, boxstyle="round,pad=0,rounding_size=0.07",
                                fc=PANEL_FILL, ec=PANEL_EDGE, lw=0.9, ls=(0, (4.4, 2.8))))
    y_next = y - ph - GAPB
    y -= PADT
    sv, sb = score["VSR_POOL"], score["STACKC"]
    t = fig.text(M / W, y / H, dn, va="top", fontweight="bold", fontsize=8, color=PANEL_TITLE)
    tw = t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi
    text(M + tw + 0.06, y - 0.005, f"one test frame, {sv[1]} questions: ViewLens answers {sv[0]} correctly, "
         f"the depth stack with the prior contrast {sb[0]}", color=MUTED)
    y -= 0.16 + 0.12
    # images in one row, cameras 16:9, BEV square
    x = M
    for v, p in views:
        w = img_h * (1.0 if v == "BEV" else 16 / 9)
        ax = fig.add_axes([x / W, (y - img_h) / H, w / W, img_h / H])
        im = Image.open(os.path.join(IMG_ROOT, "data", "img", p)).convert("RGB")
        ax.imshow(im, extent=(0, im.size[0], im.size[1], 0))
        ax.set_xticks([]), ax.set_yticks([])
        hit = top is not None and v == top[0]
        for sp in ax.spines.values():
            sp.set_color(BLUE if hit else "#bbbbbb")
            sp.set_linewidth(1.8 if hit else 0.5)
        for r in rows:
            for m in OBJ.finditer(r["q"]["question"]):
                if m.group(2) == v:
                    sx = im.size[0] / 1600.0
                    cx, cy = float(m.group(3)) * sx, float(m.group(4)) * sx
                    ax.plot([cx], [cy], marker="o", ms=5.5, mfc="none", mec="#ffd400", mew=1.1)
                    ax.text(cx + 40, cy - 30, m.group(1), color="#ffd400", fontsize=6.5, fontweight="bold")
        fig.text((x + w / 2) / W, (y + 0.02) / H, VIEW_NAME[v], ha="center", va="bottom", fontsize=6.5,
                 color=BLUE if hit else MUTED, fontweight="bold" if hit else "normal")
        x += w + gap
    y -= img_h + 0.05
    for c, s_ in zip(COLS, ["Question", "Ground truth", "ViewLens", "Depth stack + prior"]):
        text(c, y, s_, fontweight="bold", color=TEXT)
    y -= LH
    for r, wl in zip(rows, wrapped):
        text(COLS[0], y, "\n".join(wl), color=TEXT, linespacing=1.2)
        text(COLS[1], y, r["q"]["answer"], color=TEXT)
        for c, (h, _) in zip(COLS[2:], HEADS):
            a, ok = r[h]
            text(c, y, a if ok else a + " (wrong)", color=TEXT if ok else WRONG, style="normal" if ok else "italic")
        y -= LH * len(wl)
    if top:
        text(M, y - 0.03, f"For the first question ViewLens relies most on the "
             f"{VIEW_NAME[top[0]].lower().replace(' ', '-')} camera (framed), while the question names the {top[1]}.",
             color=MUTED, style="italic")
    y = y_next

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig_samples.pdf"), pad_inches=0.02, bbox_inches="tight", dpi=300)
print("wrote fig_samples")
