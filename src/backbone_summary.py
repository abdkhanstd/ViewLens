"""Numbers for the further-backbone paragraph, read from the result files: accuracy and Brier score of every readout,
the readout with the lowest Brier score, and the paired bootstrap tests of ViewLens against each readout (seeds 0-2),
with the Holm adjustment over the four comparisons of each backbone and benchmark. Writes <results_dir>/backbones.json.
usage: python backbone_summary.py <results_dir>"""
import sys, os, json, re

R = sys.argv[1]
BB = [("7b", "seeds7b", "Qwen2.5-VL-7B"), ("iv", "seedsiv2b", "InternVL3-2B"), ("llava", "seedsllava7b", "LLaVA-OneVision-7B"),
      ("idf", "seedsidf8b", "Idefics3-8B"), ("smol", "seedssmol2b", "SmolVLM2-2.2B")]
DS = ["nuscenes_qa", "drivelm", "maplm"]


def holm(ps):
    """Holm adjustment, as for the main tests (over the comparisons of one benchmark)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


out = {}
for tag, seeds, name in BB:
    for d in DS:
        mp, sp = os.path.join(R, f"main{tag}_{d}.json"), os.path.join(R, f"{seeds}_{d}.txt")
        if not (os.path.exists(mp) and os.path.exists(sp)):
            continue
        m = json.load(open(mp))
        z = json.load(open(os.path.join(R, f"zs{tag}_{d}.json")))["score"]["test"]
        TEST = re.compile(d + r"_VSR_POOL - " + d + r"_(\w+): ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\] p=([\d.]+) mcnemar=([\deE.+-]+)")
        tests = {g[0]: dict(diff=float(g[1]), ci=[float(g[2]), float(g[3])], p=float(g[4]), mcnemar=float(g[5]))
                 for g in TEST.findall(open(sp).read())}
        for (h, t), q in zip(tests.items(), holm([t["p"] for t in tests.values()])):
            t["p_holm"] = round(q, 4)
        acc = {k: round(100 * v["acc"][0], 2) for k, v in m.items()}
        brier = {k: round(v["brier"][0], 4) for k, v in m.items()}
        out[f"{name}/{d}"] = dict(acc=acc, brier=brier, zs_acc=round(100 * z["acc"], 2), best_acc=max(acc, key=acc.get),
                                  lowest_brier=min(brier, key=brier.get), tests=tests)
json.dump(out, open(os.path.join(R, "backbones.json"), "w"), indent=1)
for k, v in out.items():
    t = "  ".join(f"{h}:{x['diff']:+.2f}(p={x['p']:.4f},h={x['p_holm']:.4f},mc={x['mcnemar']:.3g})" for h, x in v["tests"].items())
    print(f"{k:32s} VL {v['acc'].get('VSR_POOL')}  best {v['best_acc']}  lowBrier {v['lowest_brier']}  ZS {v['zs_acc']}  {t}")
