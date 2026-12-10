"""Collects the robustness runs: results/robust/<type>[_flag]/<ds>_<head>_s<seed>/metrics.json -> one JSON
{type: {"plain"|"flag": {ds: {head: {metric: [mean, sd]}}}}} with mean and standard deviation over seeds.
usage: python robust_summary.py <results/robust> <out.json>"""
import sys, os, json, glob, re
import numpy as np

root, out = sys.argv[1:3]
res = {}
for d in sorted(glob.glob(os.path.join(root, "*", "*_s[0-9]", "metrics.json"))):
    typ_dir, run = d.split(os.sep)[-3:-1]
    typ, var = (typ_dir[:-5], "flag") if typ_dir.endswith("_flag") else (typ_dir, "plain")
    m = re.match(r"(nuscenes_qa|drivelm|maplm)_(.+)_s\d$", run)
    if not m:
        continue
    ds, head = m.groups()
    res.setdefault(typ, {}).setdefault(var, {}).setdefault(ds, {}).setdefault(head, []).append(json.load(open(d))["test"])
summ = {}
for typ, a in res.items():
    for var, b in a.items():
        for ds, c in b.items():
            for head, ms in c.items():
                e = {"n_seeds": len(ms)}
                for k in ms[0]:
                    v = np.array([x[k] for x in ms], float)
                    e[k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
                summ.setdefault(typ, {}).setdefault(var, {}).setdefault(ds, {})[head] = e
json.dump(summ, open(out, "w"), indent=1)
for typ in summ:
    for var in summ[typ]:
        for ds in summ[typ][var]:
            row = sorted(summ[typ][var][ds].items(), key=lambda x: -x[1]["acc"][0])
            print(typ, var, ds, " ".join(f"{h}={100 * e['acc'][0]:.2f}" for h, e in row))
