"""Download the public datasets and model weights used in this study (run on a machine with internet)."""
import os, sys
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download, hf_hub_download

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"
what = sys.argv[2] if len(sys.argv) > 2 else "all"

def ds(repo, files, sub):
    for f in files:
        p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=f, local_dir=os.path.join(ROOT, sub))
        print("ok", p, flush=True)

if what in ("all", "qa"):
    ds("data-loader/NuscenesQA_raw_data", ["questions/NuScenes_train_questions.json", "questions/NuScenes_val_questions.json"], "nuscenes_qa")
    ds("data-loader/DriveLM_raw_data", ["v1_1_train_nus.json", "v1_1_val_nus_q_only.json"], "drivelm")
    ds("JMandy/nuscenes-meta", ["sample.json", "scene.json", "log.json", "category.json", "instance.json", "calibrated_sensor.json", "sensor.json", "sample_data.json", "sample_annotation.json", "ego_pose.json", "attribute.json", "visibility.json"], "nuscenes_meta")
if what in ("all", "img"):
    ds("data-loader/DriveLM_raw_data", ["drivelm_nus_imgs_val.zip", "drivelm_nus_imgs_train.zip"], "drivelm")
if what in ("all", "models"):
    for m in ["Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"]:
        p = snapshot_download(repo_id=m, local_dir=os.path.join(ROOT, "..", "weights_base", m.split("/")[1]), max_workers=8)
        print("ok", p, flush=True)
