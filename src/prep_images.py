"""Extract camera images from the dataset archives and store them resized (JPEG quality 92).
usage: python prep_images.py <zip> [<zip> ...] --out <img_root> [--maplm --ids ids.json]
DriveLM nuScenes archives -> <img_root>/nuscenes/samples/<CAM>/<file>.jpg at 896x504.
MAPLM v0.1 archive (maplm_v0.1/<split>/<frame>/<file>.jpg) -> <img_root>/maplm/<frame>/<file>.jpg,
photographs at 896x504 and the bird's-eye-view image at 504x504."""
import argparse, io, json, os, zipfile
from multiprocessing import Pool
from PIL import Image

W, H, BEV = 896, 504, 504


def dst_of(nm, out, maplm):
    parts = nm.split("/")
    if maplm:
        return os.path.join(out, "maplm", parts[-2], parts[-1])
    return os.path.join(out, "nuscenes", "samples", parts[-2], parts[-1])


def work(args):
    zp, names, out, maplm = args
    z = zipfile.ZipFile(zp)
    n = 0
    for nm in names:
        dst = dst_of(nm, out, maplm)
        if os.path.exists(dst):
            continue
        size = (BEV, BEV) if "bev" in nm.lower() else (W, H)
        im = Image.open(io.BytesIO(z.read(nm))).convert("RGB").resize(size, Image.BICUBIC)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im.save(dst, quality=92)
        n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--maplm", action="store_true")
    ap.add_argument("--ids", default=None, help="json list of frame ids to keep (MAPLM)")
    a = ap.parse_args()
    keep = set(json.load(open(a.ids))) if a.ids else None
    jobs = []
    for zp in a.zips:
        names = [n for n in zipfile.ZipFile(zp).namelist() if n.lower().endswith(".jpg")]
        if a.maplm:
            names = [n for n in names if keep is None or n.split("/")[-2] in keep]
        else:
            names = [n for n in names if "/CAM_" in n]
        for i in range(0, len(names), 200):
            jobs.append((zp, names[i:i + 200], a.out, a.maplm))
    with Pool(a.procs) as p:
        print("written", sum(p.map(work, jobs)))
