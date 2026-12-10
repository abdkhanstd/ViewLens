"""Write an aria2c input file for a Hugging Face repo served through a mirror (for servers without direct access).
usage: python hf_aria.py <repo_id> <repo_type model|dataset> <local_dir> <out_list> [glob ...]"""
import fnmatch, os, sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import HfApi

repo, rtype, local, out = sys.argv[1:5]
globs = sys.argv[5:] or ["*"]
info = HfApi().repo_info(repo, repo_type=rtype)
ep = os.environ["HF_ENDPOINT"]
prefix = f"{ep}/datasets/{repo}" if rtype == "dataset" else f"{ep}/{repo}"
n = 0
with open(out, "w") as f:
    for s in info.siblings:
        if not any(fnmatch.fnmatch(s.rfilename, g) for g in globs):
            continue
        d, b = os.path.split(os.path.join(local, s.rfilename))
        f.write(f"{prefix}/resolve/main/{s.rfilename}\n  dir={d}\n  out={b}\n")
        n += 1
print("files", n)
