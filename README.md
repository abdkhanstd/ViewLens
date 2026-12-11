# ViewLens

ViewLens reads a frozen vision-language model (VLM) camera by camera to answer driving questions. The camera images
are encoded once into a key-value cache. Each question is then read against that cache under attention masks that
expose all cameras, each single camera, or none. A small head (about four million parameters) fuses these readings
over deep layers, contrasts them with the reading that hides all camera images and pools the cameras. The
backbone is never changed.

This repository holds the code, the split files, the trained heads and the result files of the study on
NuScenes-QA, DriveLM and MAPLM-QA with Qwen2.5-VL-3B, and of the checks on Qwen2.5-VL-7B, InternVL3-2B,
LLaVA-OneVision-7B, Idefics3-8B and SmolVLM2-2.2B.

## Requirements

Python 3.10 or later, one or more CUDA GPUs (24 GB is enough for the 3B model).

```
pip install torch==2.5.1 torchvision==0.20.1 transformers==4.57.1 peft accelerate numpy scipy pillow safetensors matplotlib num2words
```

The scripts expect the repository at `~/dv`, with `data/img`, `feats`, `results`, `logs` and `weights_base` below it.

## Data

| Dataset | Source | Licence |
|---|---|---|
| nuScenes images (DriveLM keyframes) | https://www.nuscenes.org, via the DriveLM release | nuScenes terms of use |
| NuScenes-QA | https://github.com/qiantianwen/NuScenes-QA | MIT |
| DriveLM-nuScenes | https://github.com/OpenDriveLab/DriveLM | CC BY-NC-SA 4.0 (language data) |
| MAPLM-QA v2 | https://huggingface.co/datasets/LLVM-AD/maplm_v2 | CC BY-NC 3.0 |

DriveLM and MAPLM-QA v2 may be used for non-commercial purposes only.

`data_proc/` holds the processed question files of every split, the answer vocabularies and the frame lists, so
that the splits of the paper are used exactly. `src/prep_nuscenes.py` and `src/prep_maplm.py` rebuild them from the
original annotations. `scripts/setup_server.sh` downloads the two Qwen2.5-VL models, the DriveLM keyframes and the
MAPLM v0.1 images used in the paper, and resizes the images (`src/prep_images.py`). `download_data.py` fetches the
NuScenes-QA and DriveLM annotations, the DriveLM keyframes and the two Qwen2.5-VL models directly from the Hugging
Face Hub, without resizing. `download_maplm.py` fetches MAPLM images from the v2 release instead, which the paper
does not use. The models of the further backbones are fetched with `scripts/dl_model.sh`.

## Pipeline

1. **Features.** `src/extract.py` runs the frozen VLM once per frame and stores, for every question, the readings
   under the K+2 attention masks (`--view_states`), the standard last-token states and the zero-shot answer scores.
   `scripts/run_extract.sh` shards this over GPUs. `--selftest` checks that the cached two-stage pass matches one
   full forward pass.
2. **Heads.** `src/train_head.py` trains ViewLens (`VSR_POOL`) and the baselines on the stored features (one feature
   load for a list of configurations, see `scripts/cfg_*.json`). `src/heads.py` defines all heads.
3. **Evaluation.** `src/aggregate.py` averages the seeds and runs the paired cluster-bootstrap and McNemar tests,
   `src/summarize.py` collects the runs into one file per benchmark, `src/extra_tests.py` adds the ablation and
   image-contribution tests, and `src/eval_zeroshot.py` scores the frozen model without training.
   The ablations, including the head on the blank reading (`BLIND_V`), run with
   `bash scripts/run_multi.sh <gpu> abl cfg_abl "q3b_nus:nuscenes_qa q3b_nus:drivelm q3b_maplm:maplm"`, and the
   question-only control (`BLIND_T`, the same head on the text-only question states) with `cfg_blindt` in place of
   `cfg_abl`.
4. **Paper tables and figures.** `src/make_tables.py` and `src/make_figs.py` build them from `results/`.
   `src/sample_figure.py` draws the figure of test samples from the resized images in `data/img`.

Further studies:

- **Robustness** (`scripts/run_robust*.sh`, `src/corrupt.py`, `src/eval_head.py`): fog, darkness and motion blur at
  three severities, black cameras and a wrong camera feed, silent or flagged.
- **Attribution** (`scripts/run_loo_attrib.sh`, `scripts/run_perm_attrib.sh`, `src/loo_attrib.py`,
  `src/attrib_perm.py`): hiding one camera at a time through the attention masks, and moving the images between
  camera slots.
- **Fine-tuning baseline** (`scripts/run_lora.sh`, `src/lora_train.py`): LoRA on the same backbone and questions.
- **Further backbones** (`scripts/run_family.sh`): the same protocol for any supported model family, for example
  `bash scripts/run_family.sh idf8b weights_base/Idefics3-8B-Llama3 feats 18,22,25,29 16 "0 1" 16 "0 1 1"`.
- **Cost** (`src/latency.py`) and depth profile (`src/depth_profile.py`).

The corruption parameters are part of `src/corrupt.py`. The camera derangement and the failure draws are seeded with
the frame identifier, so every run reproduces them exactly.

## Trained heads and results

The summary files from which the tables and figures of the paper are built are in `results/`. The trained heads and
the per-run outputs are attached to release `v1.0` of this repository as two archives that unpack into the
repository root:

- `ViewLens_weights.zip` gives `weights/`, the trained ViewLens heads (`head.pt` with its `metrics.json`) for every
  benchmark and seed: `q3b_nus` and `q3b_maplm` (Qwen2.5-VL-3B), `abl` (ViewLens with view dropout), and `q7b`,
  `iv2b`, `llava7b`, `idf8b` and `smol2b` for the further backbones.
- `ViewLens_results_runs.zip` gives the run folders below `results/`, with the metrics and the validation and test
  predictions of every run, including the baselines, the ablations and the robustness and attribution runs.

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences, and so do the
files in `data_proc/` derived from them: NuScenes-QA (MIT), DriveLM (CC BY-NC-SA 4.0) and MAPLM-QA v2
(CC BY-NC 3.0). No nuScenes images are included.
