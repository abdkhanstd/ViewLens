"""Paper figures (PDF, Times New Roman) from the result summaries in code/results.
usage: python make_figs.py <results_dir> <fig_dir> [names...]"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3:])
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 9,
                     "axes.labelsize": 8.5, "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
                     "xtick.color": "#444444", "ytick.color": "#444444", "pdf.fonttype": 42})
# one fixed colour per method in every figure (validated categorical slots)
COL = {"VSR_POOL": "#257de0", "STACKC": "#f47230", "FLAT": "#00b894", "PROBE_MLP": "#f2a600", "BLIND": "#ee7fac", "LORA": "#008a17",
       "ZS": "#6a4ce2", "STACK": "#ec4647"}
NAME = {"VSR_POOL": "ViewLens", "STACKC": "Depth stack + prior", "FLAT": "Token attention (L18)", "PROBE_MLP": "MLP probe (L18)",
        "BLIND": "Text probe", "LORA": "LoRA", "ZS": "Zero-shot score", "STACK": "Depth stack"}
DS = [("nuscenes_qa", "NuScenes-QA"), ("drivelm", "DriveLM"), ("maplm", "MAPLM")]
TYPES = {"nuscenes_qa": [("exist", "exist"), ("count", "count"), ("object", "object"), ("status", "status"), ("comparison", "compare")],
         "drivelm": [("perception_yn", "percep."), ("prediction_yn", "predict."), ("planning_yn", "plan."), ("behavior_steer", "steer"), ("behavior_speed", "speed")],
         "maplm": [("SCN", "scene"), ("QLT", "quality"), ("INT", "intersect."), ("LAN", "lanes"), ("SPEED", "speed")]}


def load(n):
    p = os.path.join(R, n)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def fig_types():
    # gain of each readout over the same head on the question-only prompt (no images), the reference for what needs the images
    heads = ["PROBE_MLP_Q27", "FLAT_Q27", "STACKC", "VSR_POOL"]
    col = {"PROBE_MLP_Q27": COL["PROBE_MLP"], "FLAT_Q27": COL["FLAT"], "STACKC": COL["STACKC"], "VSR_POOL": COL["VSR_POOL"]}
    name = {"PROBE_MLP_Q27": "MLP probe (L27)", "FLAT_Q27": "Token attention (L27)", "STACKC": NAME["STACKC"], "VSR_POOL": NAME["VSR_POOL"]}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), constrained_layout=True)
    for ax, (d, title) in zip(axs, DS):
        m = load(f"main_{d}.json")
        ref = load(f"abl_{d}.json")["BLIND_T"]["by_type"]
        ty = TYPES[d]
        x = np.arange(len(ty))
        w = 0.19
        for i, h in enumerate(heads):
            v = [100 * (m[h]["by_type"][t][0] - ref[t][0]) for t, _ in ty]
            ax.bar(x + (i - 1.5) * (w + 0.012), v, w, color=col[h], label=name[h], linewidth=0)
        ax.axhline(0, color="#666666", lw=0.6)
        ax.set_xticks(x, [f"{lab}\n({100 * ref[t][0]:.1f})" for t, lab in ty])
        ax.set_title(title)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("Gain over question-only head (points)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.12))
    save(fig, "fig_types")


def fig_risk():
    heads = ["BLIND", "PROBE_MLP", "FLAT", "STACKC", "VSR_POOL"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), constrained_layout=True)
    for ax, (d, title) in zip(axs, DS):
        for h in heads:
            p = os.path.join(R, "pred", f"{d}_{h}_s0.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            lp = z["logp"] / float(z["T"])
            pr = np.exp(lp - lp.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            conf, err = pr.max(1), (pr.argmax(1) != z["y"]).astype(float)
            o = np.argsort(-conf)
            cov = np.arange(1, len(o) + 1) / len(o)
            risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
            ax.plot(cov[len(o) // 50:], 100 * risk[len(o) // 50:], color=COL[h], lw=1.4 if h == "VSR_POOL" else 1.0, label=NAME[h])
        ax.set_title(title)
        ax.set_xlabel("Coverage")
        ax.grid(color="#e6e6e6", lw=0.5)
        ax.set_xlim(0.02, 1)
    axs[0].set_ylabel("Error on answered questions (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.12))
    save(fig, "fig_risk")


def fig_depth():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1), constrained_layout=True)
    for ax, (d, title) in zip(axs, DS):
        z = load(os.path.join("depth", f"depth_{d}.json"))
        m = load(f"main_{d}.json")
        if z is None:
            continue
        ax.axvspan(20, 34, color="#eef3fb", lw=0)
        ax.axvline(18, color="#999999", lw=0.6, ls=":")
        for key, h, lab in [("fused", "PROBE_MLP", "full prompt"), ("text", "BLIND", "question only")]:
            L = [r["layer"] for r in z[key]]
            ax.plot(L, [100 * r["val"] for r in z[key]], color=COL[h], lw=1.4, marker="o", ms=3, label=f"{lab}, validation")
            ax.plot(L, [100 * r["test"] for r in z[key]], color=COL[h], lw=0.9, ls=":", label=f"{lab}, test")
        ax.axhline(100 * m["VSR_POOL"]["acc"][0], color=COL["VSR_POOL"], lw=1.2, ls="--", label="ViewLens, test")
        ax.set_title(title)
        ax.set_xlabel("Layer")
        ax.set_xticks([3, 9, 15, 21, 27, 33])
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.1), fontsize=7)
    save(fig, "fig_depth")


def fig_data():
    heads = ["FLAT", "STACKC", "VSR_POOL"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0), constrained_layout=True)
    for ax, (d, title) in zip(axs, DS):
        a, m = load(f"abl_{d}.json"), load(f"main3_{d}.json")
        if a is None or m is None:
            continue
        for h in heads:
            pts = [(f, a.get(f"{h}_f{f}")) for f in (0.1, 0.3)] + [(1.0, m.get(h))]
            pts = [(f, e) for f, e in pts if e]
            x = [100 * f for f, _ in pts]
            y = np.array([100 * e["acc"][0] for _, e in pts])
            sd = np.array([100 * e["acc"][1] for _, e in pts])
            ax.plot(x, y, color=COL[h], lw=1.4 if h == "VSR_POOL" else 1.0, marker="o", ms=3, label=NAME[h])
            ax.fill_between(x, y - sd, y + sd, color=COL[h], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xticks([10, 30, 100], ["10%", "30%", "100%"])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel("Training frames")
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Test accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig_data")


def fig_sev():
    """accuracy averaged over fog, dark and blur at each severity (0 = clean)"""
    R_ = load("robust_summary.json")
    corr = ["fog", "dark", "blur"]
    keys = {1: [c + "-1" for c in corr], 2: corr, 3: [c + "-3" for c in corr]}
    if not R_ or not all(k in R_ for v in keys.values() for k in v):
        print("fig_sev: severity runs missing")
        return
    heads = [("PROBE_MLP_Q27", COL["PROBE_MLP"], "MLP probe (L27)"), ("FLAT_Q27", COL["FLAT"], "Token attention (L27)"),
             ("STACK", COL["STACK"], "Depth stack"),
             ("STACKC", COL["STACKC"], "Depth stack + prior"), ("VSR_POOL", COL["VSR_POOL"], "ViewLens")]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0), constrained_layout=True)
    for ax, (d, title) in zip(axs, DS):
        m = load(f"main_{d}.json")
        for h, c, lab in heads:
            y = [100 * m[h]["acc"][0]]
            for s in (1, 2, 3):
                v = [R_[k]["plain"][d][h]["acc"][0] for k in keys[s] if h in R_[k]["plain"].get(d, {})]
                y.append(100 * np.mean(v) if len(v) == 3 else np.nan)
            ax.plot([0, 1, 2, 3], y, color=c, lw=1.4 if h == "VSR_POOL" else 1.0, marker="o", ms=3, label=lab)
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
        ax.set_title(title)
        ax.set_xlabel("Corruption severity")
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig_sev")


FIGS = {"fig_types": fig_types, "fig_risk": fig_risk, "fig_depth": fig_depth, "fig_data": fig_data, "fig_sev": fig_sev}
for n, fn in FIGS.items():
    if not ONLY or n in ONLY:
        fn()
