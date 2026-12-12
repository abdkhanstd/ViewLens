"""Writes the result tables of the paper from the result summaries in code/results into the marked blocks
(%BEGIN-AUTO:name ... %END-AUTO:name) of the paper's main.tex. Blocks whose inputs are missing are left unchanged.
usage: python make_tables.py <results_dir> <main.tex>"""
import json, os, re, sys

R, TEX = sys.argv[1], sys.argv[2]
DS = [("nuscenes_qa", "NuScenes-QA"), ("drivelm", "DriveLM"), ("maplm", "MAPLM")]


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def put(tex, name, body):
    pat = re.compile(r"(%BEGIN-AUTO:" + re.escape(name) + r"\n).*?(%END-AUTO:" + re.escape(name) + r")", re.S)
    if not pat.search(tex):
        raise KeyError(name)
    return pat.sub(lambda m: m.group(1) + body.rstrip("\n") + "\n" + m.group(2), tex)


def sg(x, plus=False):
    """signed number with a typographic minus"""
    t = f"{x:+.2f}" if plus else f"{x:.2f}"
    return t.replace("-", "$-$")


def f(x, k=2):
    return f"{x:.{k}f}"


def tab_data():
    rows = [("NuScenes-QA", "6 cameras", "30", "38160 / 2853", "5523 / 407", "11309 / 799", "149 scenes"),
            ("DriveLM", "6 cameras", "12", "88563 / 2853", "12457 / 407", "24886 / 812", "140 scenes"),
            ("MAPLM", "3 cameras + BEV", "31", "29382 / 6000", "7359 / 1500", "7373 / 1500", "1500 frames")]
    s = ["\\begin{table}[!tbp]", "\\centering", "\\caption{Benchmarks. Answer vocabulary size, questions / frames per split, and the clusters resampled in the paired bootstrap of the test set.}\\label{tab:data}",
         "\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
         "Benchmark & Views & Answers & Train & Val & Test & Test clusters\\\\", "\\midrule"]
    s += [" & ".join(r) + "\\\\" for r in rows]
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


ROWS = [("ZS", "Zero-shot score"), ("ZSGEN", "Zero-shot generation"), ("BLIND", "Text probe (no images)"),
        ("PROBE_LIN", "Linear probe (L18) \\cite{alain2017understanding}"), ("PROBE_MLP", "MLP probe (L18) \\cite{alain2017understanding}"), ("PROBE_MLP_Q27", "MLP probe (L27) \\cite{alain2017understanding}"),
        ("FLAT", "Token attention (L18) \\cite{li2023blip}"), ("FLAT_Q27", "Token attention (L27) \\cite{li2023blip}"), ("VFR", "Per-view operators \\cite{maron1997framework}"),
        ("STACK", "Depth stack"), ("STACKC", "Depth stack + prior"), ("BLIND_V", "Blank-reading head"),
        ("BLIND_T", "Question-only head"), ("LORA", "LoRA fine-tuning \\cite{hu2022lora}"),
        ("VSR_POOL", "\\textbf{ViewLens (ours)}")]


def cell(ds, key):
    """returns (acc, sd, ece, brier) in percent / raw, or None"""
    if key in ("ZS", "ZSGEN"):
        z = load(f"zs_{ds}.json")
        if not z:
            return None
        if key == "ZSGEN":
            return (100 * z["gen"]["acc"], None, None, None)
        t = z["score"]["test"]
        return (100 * t["acc"], None, 100 * t["ece"], t["brier"])
    if key == "LORA":
        z = load(f"lora_{ds}.json")
        if not z:
            return None
        t = z["score"]["test"]
        return (100 * t["acc"], None, 100 * t["ece"], t["brier"])
    m = load(f"abl_{ds}.json" if key in ("BLIND_V", "BLIND_T") else f"main_{ds}.json")
    if not m or key not in m:
        return None
    e = m[key]
    return (100 * e["acc"][0], 100 * e["acc"][1], 100 * e["ece"][0], e["brier"][0])


def tab_main():
    keys = [k for k, _ in ROWS if any(cell(d, k) for d, _ in DS)]
    best = {}
    for d, _ in DS:
        frozen = [cell(d, k) for k in keys if k not in ("LORA",) and cell(d, k)]
        best[d] = (max(round(c[0], 2) for c in frozen), min(round(c[2], 2) for c in frozen if c[2] is not None), min(round(c[3], 4) for c in frozen if c[3] is not None))
    s = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{Test results with the frozen Qwen2.5-VL-3B backbone. Accuracy (\\%) is the mean $\\pm$ standard deviation over five seeds, ECE (\\%) and Brier score are means. Zero-shot rows and LoRA are single runs, and the same head on the blank reading (image tokens hidden) and on the question-only prompt (no images) uses seeds 0 to 2. LoRA updates the backbone and is shown for reference. L18 and L27 give the layer that a probe or token attention reads. Bold marks the best frozen readout per column.}\\label{tab:main}",
         "\\footnotesize\\setlength{\\tabcolsep}{0.45pt}", "\\begin{tabular}{@{}l" + "rrr" * 3 + "@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in DS) + "\\\\",
         "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(3)),
         "Method & " + " & ".join(["Acc & ECE & Brier"] * 3) + "\\\\", "\\midrule"]
    for k, name in ROWS:
        if k not in keys:
            continue
        if k in ("BLIND_V", "LORA", "VSR_POOL"):
            s.append("\\midrule")
        cells = []
        for d, _ in DS:
            c = cell(d, k)
            if not c:
                cells += ["--"] * 3
                continue
            acc = f(c[0]) + (f"$\\pm${f(c[1])}" if c[1] is not None else "")
            if k != "LORA" and round(c[0], 2) == best[d][0]:
                acc = "\\textbf{" + acc + "}"
            ece = "--" if c[2] is None else ("\\textbf{%s}" % f(c[2]) if k != "LORA" and round(c[2], 2) == best[d][1] else f(c[2]))
            br = "--" if c[3] is None else ("\\textbf{%s}" % f(c[3], 4) if k != "LORA" and round(c[3], 4) == best[d][2] else f(c[3], 4))
            cells += [acc, ece, br]
        s.append(name + " & " + " & ".join(cells) + "\\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


TESTS = [("BLIND", "Text probe"), ("PROBE_MLP", "MLP probe (L18)"), ("PROBE_MLP_Q27", "MLP probe (L27)"), ("FLAT", "Token attention (L18)"),
         ("FLAT_Q27", "Token attention (L27)"), ("VFR", "Per-view operators"), ("STACK", "Depth stack"), ("STACKC", "Depth stack + prior")]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def tab_tests():
    T = {d: load(f"tests_{d}.json") for d, _ in DS}
    X = load("extra_tests.json") or {}
    if not all(T.values()):
        return None
    s = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{Paired comparison of ViewLens with each baseline on the test sets: accuracy difference $\\Delta$ in points with its 95\\% cluster-bootstrap confidence interval (CI) (seed-averaged correctness, five seeds), bootstrap $p$, bootstrap $p$ after the Holm adjustment over the comparisons of each benchmark, and McNemar $p$ on seed 0. The comparisons with the same head on the blank reading and on the question-only prompt use seeds 0 to 2 of both readouts. A value marked $\\le$ is the Holm adjustment of a bootstrap $p$ at its floor of 1/2000.}\\label{tab:tests}",
         "\\footnotesize\\setlength{\\tabcolsep}{5pt}", "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
         "ViewLens minus & $\\Delta$ & 95\\% CI & $p$ & $p_{\\mathrm{Holm}}$ & $p_{\\mathrm{McN}}$\\\\"]
    for d, dn in DS:
        s += ["\\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{dn}}}}}\\\\"]
        rows = [(name, T[d][f"tests_vs_{d}_VSR_POOL"].get(f"{d}_{k}")) for k, name in TESTS]
        if X.get(d, {}).get("abl", {}).get("BLIND_V"):
            rows.append(("Blank-reading head", X[d]["abl"]["BLIND_V"]))
        if X.get(d, {}).get("abl", {}).get("BLIND_T"):
            rows.append(("Question-only head", X[d]["abl"]["BLIND_T"]))
        rows = [(n, t) for n, t in rows if t]
        adj = holm([t["p_boot"] for _, t in rows])
        for (name, t), pa in zip(rows, adj):
            s.append(f"{name} & {sg(100 * t['diff'], True)} & [{sg(100 * t['ci'][0])}, {sg(100 * t['ci'][1])}] & {pfmt(t['p_boot'])} & {('$\le$%.3f' % pa) if t['p_boot'] <= 0.0005 else pfmt(pa)} & {pfmt(t['mcnemar_p'])}\\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


def pfmt(p):
    if p <= 0.0005:
        return "$<$0.001"
    return f"{p:.3f}"


ABL = [("main3", "VSR_POOL", "ViewLens (full)"),
       ("main3", "STACKC", "without camera readings"),
       ("main3", "VSR_POOL_NONULL", "without blank reading"),
       ("abl", "VSR_POOL_L27", "one layer (27)"),
       ("abl", "STACKC_L27", "one layer, without camera readings"),
       ("main3", "VSR", "operators instead of pooling"),
       ("abl", "BLIND_V", "blank reading, same head"),
       ("abl", "BLIND_T", "question only, same head"),
       ("main3", "BLIND", "question only, linear probe")]


def tab_abl():
    S = {d: {"main3": load(f"main3_{d}.json"), "abl": load(f"abl_{d}.json")} for d, _ in DS}
    X = load("extra_tests.json")
    if not all(v["main3"] and v["abl"] for v in S.values()):
        return None
    if X and all(X.get(d, {}).get("abl") for d, _ in DS):
        return tab_abl_ci(S, X)
    s = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{Ablations with the 3B backbone, one change at a time (test accuracy in \\%, mean $\\pm$ standard deviation over seeds 0 to 2, and difference $\\Delta$ to the full model in points). The last three rows remove most or all image information (input-information ablation). The first two keep the depth fusion of ViewLens and give it the blank reading, which hides the image tokens, or a prompt with the question alone, and the third is the linear probe on the question alone.}\\label{tab:abl}",
         "\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}l" + "rr" * 3 + "@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in DS) + "\\\\",
         "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(3)),
         "Variant & " + " & ".join(["Acc & $\\Delta$"] * 3) + "\\\\", "\\midrule"]
    for src, key, name in ABL:
        cells = []
        for d, _ in DS:
            e, full = S[d][src].get(key), S[d]["main3"]["VSR_POOL"]
            if e is None:
                cells += ["--", "--"]
                continue
            cells += [f"{100 * e['acc'][0]:.2f}$\\pm${100 * e['acc'][1]:.2f}",
                      "" if key == "VSR_POOL" and src == "main3" else sg(100 * (e['acc'][0] - full['acc'][0]), True)]
        s.append(name + " & " + " & ".join(cells) + "\\\\")
        if key == "VSR_POOL":
            s.append("\\midrule")
        if key == "VSR":
            s.append("\\midrule")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


def tab_abl_ci(S, X):
    s = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{Ablations with the 3B backbone, one change at a time (seeds 0 to 2). The first row gives the test accuracy (\\%) of the full model, the other rows the difference $\\Delta$ to it in points with its 95\\% cluster-bootstrap confidence interval (CI). The last three rows remove most or all image information (input-information ablation). The first two keep the depth fusion of ViewLens and give it the blank reading, which hides the image tokens, or a prompt with the question alone, and the third is the linear probe on the question alone.}\\label{tab:abl}",
         "\\footnotesize\\setlength{\\tabcolsep}{2.4pt}", "\\begin{tabular}{@{}l" + "rr" * 3 + "@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in DS) + "\\\\",
         "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(3)),
         "Variant & " + " & ".join(["$\\Delta$ & 95\\% CI"] * 3) + "\\\\", "\\midrule"]
    full = [S[d]["main3"]["VSR_POOL"] for d, _ in DS]
    s.append("ViewLens (full), accuracy & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{100 * e['acc'][0]:.2f}$\\pm${100 * e['acc'][1]:.2f}}}" for e in full) + "\\\\")
    s.append("\\midrule")
    for src, key, name in ABL[1:]:
        cells = []
        for d, _ in DS:
            t = X[d]["abl"].get(key)
            if t is None:
                cells += ["--", "--"]
                continue
            cells += [sg(-100 * t["diff"], True), f"[{sg(-100 * t['ci'][1])}, {sg(-100 * t['ci'][0])}]"]
        s.append(name + " & " + " & ".join(cells) + "\\\\")
        if key == "VSR":
            s.append("\\midrule")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


ROB_HEADS = [("PROBE_MLP", "MLP probe L18"), ("PROBE_MLP_Q27", "MLP probe L27"), ("FLAT", "Token attn. L18"), ("FLAT_Q27", "Token attn. L27"),
             ("STACK", "Depth stack"),
             ("STACKC", "Depth stack + prior"), ("VSR_POOL", "ViewLens"), ("VSR_POOL_DV", "ViewLens, view dropout")]
ROB_COLS = [("clean", None), ("fog", "plain"), ("dark", "plain"), ("blur", "plain"), ("crash1", "plain"), ("crash1", "flag"),
            ("crash2", "plain"), ("crash2", "flag"), ("foreign1", "plain"), ("foreign1", "flag")]


def tab_robust():
    R_ = load("robust_summary.json")
    if not R_ or not all(t in R_ for t in ("fog", "dark", "blur", "crash1", "crash2", "foreign1")):
        return None
    s = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{Test accuracy (\\%) under image corruptions at the moderate severity and under camera failures (mean over five seeds). Corruptions affect all views. In the failure settings one or two random views per frame are black, or one random view shows the same camera of another scene (wrong feed), either silently or flagged. When flagged, the readouts of the question state read the question without the failed views, ViewLens also drops their camera readings, and token attention masks their image tokens. The question reading without the failed views was not stored at layer 18, so the middle-layer probe has no flagged result. Bold marks the best readout per column and benchmark.}\\label{tab:robust}",
         "\\footnotesize\\setlength{\\tabcolsep}{2.1pt}", "\\begin{tabular}{@{}lrrrrrrrrrr@{}}", "\\toprule",
         " & & & & & \\multicolumn{2}{c}{One black} & \\multicolumn{2}{c}{Two black} & \\multicolumn{2}{c}{Wrong feed}\\\\",
         "\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
         "Readout & Clean & Fog & Dark & Blur & silent & flag. & silent & flag. & silent & flag.\\\\"]
    for d, dn in DS:
        main, abl = load(f"main_{d}.json"), load(f"abl_{d}.json") or {}
        s += ["\\midrule", f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{dn}}}}}\\\\"]
        cols = []
        for h, _ in ROB_HEADS:
            row = []
            for typ, var in ROB_COLS:
                if typ == "clean":
                    e = (abl if h.endswith("_DV") else main).get(h)
                else:
                    e = R_.get(typ, {}).get(var, {}).get(d, {}).get(h)
                row.append(100 * e["acc"][0] if e else None)
            cols.append(row)
        for j, (h, name) in enumerate(ROB_HEADS):
            cells = []
            for c in range(len(ROB_COLS)):
                v = cols[j][c]
                if v is None:
                    cells.append("--")
                    continue
                best = max(round(x[c], 2) for x in cols if x[c] is not None)
                cells.append(f"\\textbf{{{v:.2f}}}" if round(v, 2) == best else f"{v:.2f}")
            s.append(name + " & " + " & ".join(cells) + "\\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


ROWS7 = [("ZS", "Zero-shot score"), ("PROBE_MLP", "MLP probe (middle layer)"), ("BLIND_V", "Blank reading (image tokens hidden)"),
         ("STACK", "Depth stack"), ("STACKC", "Depth stack + prior"), ("VSR_POOL", "ViewLens")]


BACKBONES = [("7b", "Qwen2.5-VL-7B", "16, 19, 22, 25 of 28"), ("iv", "InternVL3-2B", "16, 19, 22, 25 of 28"),
             ("llava", "LLaVA-OneVision-7B", "16, 19, 22, 25 of 28"), ("idf", "Idefics3-8B", "18, 22, 25, 29 of 32"),
             ("smol", "SmolVLM2-2.2B", "14, 16, 19, 21 of 24")]


def tab_7b():
    """further backbones: one row group per model whose result files exist"""
    groups = []
    for tag, name, _ in BACKBONES:
        M = {d: load(f"main{tag}_{d}.json") for d, _ in DS}
        Z = {d: load(f"zs{tag}_{d}.json") for d, _ in DS}
        if all(M.values()) and all(Z.values()):
            groups.append((name, M, Z, tag))
    if not groups:
        return None
    def and_list(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    names = and_list([n for n, _, _, _ in groups])
    by_layers = {}
    for t, n, l in BACKBONES:
        if any(g[3] == t for g in groups):
            by_layers.setdefault(l, []).append(n)
    items = []
    for l, ns in by_layers.items():
        nums, depth = l.split(" of ")
        items.append(f"layers {and_list(nums.split(', '))} of {depth} for {and_list(ns)}")
    lay = items[0] if len(items) == 1 else ", ".join(items[:-1]) + ", and " + items[-1]
    s = ["\\begin{table}[!tbp]", "\\centering",
         f"\\caption{{Further backbones, {names} (test accuracy in \\%, mean $\\pm$ standard deviation over seeds 0 to 2, and Brier score). ViewLens and the depth stacks read four layers at 0.56 to 0.91 of the depth of the language model ({lay}), and the MLP probe reads its middle layer. Bold marks the most accurate readout per backbone and benchmark.}}\\label{{tab:7b}}",
         "\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}l" + "rr" * 3 + "@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in DS) + "\\\\",
         "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(3)),
         "Readout & " + " & ".join(["Acc & Brier"] * 3) + "\\\\"]
    for gname, M, Z, _ in groups:
        s += ["\\midrule", f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{gname}}}}}\\\\"]
        best = {d: max(round(M[d][k]["acc"][0], 4) for k, _ in ROWS7 if k in M[d]) for d, _ in DS}
        for k, name in ROWS7:
            cells = []
            for d, _ in DS:
                if k == "ZS":
                    t = Z[d]["score"]["test"]
                    cells += [f"{100 * t['acc']:.2f}", f"{t['brier']:.4f}"]
                    continue
                e = M[d].get(k)
                if not e:
                    cells += ["--", "--"]
                    continue
                a = f"{100 * e['acc'][0]:.2f}$\\pm${100 * e['acc'][1]:.2f}"
                cells += [f"\\textbf{{{a}}}" if round(e["acc"][0], 4) == best[d] else a, f"{e['brier'][0]:.4f}"]
            s.append(name + " & " + " & ".join(cells) + "\\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


def tab_cost():
    L = {d: load(os.path.join("latency", f"lat_{d}.json")) for d, _ in DS}
    if not all(L.values()):
        return None
    gpu = L["nuscenes_qa"]["summary"]["gpu"].replace("NVIDIA ", "")
    s = ["\\begin{table}[!tbp]", "\\centering",
         f"\\caption{{Inference cost per test frame with the 3B backbone (mean over 40 frames on one shared {gpu} GPU). Standard inference reads every question once against the cached image prefix and applies the MLP probe. ViewLens reads every question under $K{{+}}2$ masks and applies its head. Times include the image prefix pass. Memory is the peak GPU memory of the question passes on top of the model and the cache.}}\\label{{tab:cost}}",
         "\\footnotesize\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
         " & & \\multicolumn{2}{c}{Tokens} & \\multicolumn{2}{c}{Time (s)} & \\multicolumn{2}{c}{Memory (GB)}\\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "Benchmark & Questions & standard & ViewLens & standard & ViewLens & standard & ViewLens\\\\", "\\midrule"]
    for d, dn in DS:
        x = L[d]["summary"]
        s.append(f"{dn} & {x['nq']:.1f} & {x['tok_standard']:.0f} & {x['tok_viewlens']:.0f} & {x['frame_standard_s']:.2f} & {x['frame_viewlens_s']:.2f} & {x['mem_one_gb']:.2f} & {x['mem_views_gb']:.2f}\\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


def main():
    tex = open(TEX, encoding="utf-8").read()
    for name, fn in [("tab_data", tab_data), ("tab_main", tab_main), ("tab_tests", tab_tests), ("tab_abl", tab_abl), ("tab_robust", tab_robust),
                     ("tab_cost", tab_cost), ("tab_7b", tab_7b)]:
        body = fn()
        if body:
            try:
                tex = put(tex, name, body)
                print("filled", name)
            except KeyError:
                print("no marker", name)
    open(TEX, "w", encoding="utf-8", newline="\n").write(tex)


if __name__ == "__main__":
    main()
