<div align="center">

# TRACE-GS: On-Policy Trajectory Distillation with Privileged Geometric Conditioning for Sparse-View 3DGS Restoration (AAAI 2027)

[Linlian Jiang](https://linlianjiang.github.io/)<sup>1,2</sup>, [Yuchen Xi](https://openreview.net/profile?id=~Yuchen_Xi1)<sup>3</sup>, [Sadman Rakib Pinon](https://srpinon.com/)<sup>1,2</sup>, [Ruigang Yang](https://scholar.google.com/citations?hl=zh-CN&user=yveq40QAAAAJ&view_op=list_works&sortby=pubdate)<sup>3</sup>, [Yang Wang](https://kywang.github.io/)<sup>1,2†</sup>, [Xinxin Zuo](https://sites.google.com/site/xinxinzuohome/home)<sup>1†</sup>

<sup>1</sup>Concordia University &nbsp; <sup>2</sup>Mila – Quebec AI Institute &nbsp; <sup>3</sup>Shanghai Jiao Tong University

[![Project Page](https://img.shields.io/badge/Project_Page-0F766E?style=for-the-badge&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjEwIi8%2BPGxpbmUgeDE9IjIiIHkxPSIxMiIgeDI9IjIyIiB5Mj0iMTIiLz48cGF0aCBkPSJNMTIgMmExNS4zIDE1LjMgMCAwIDEgNCAxMCAxNS4zIDE1LjMgMCAwIDEtNCAxMCAxNS4zIDE1LjMgMCAwIDEtNC0xMCAxNS4zIDE1LjMgMCAwIDEgNC0xMHoiLz48L3N2Zz4%3D)](https://linlianjiang.github.io/trace-gs/)
&nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-2608.10286-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.10286)
&nbsp;
[![PDF](https://img.shields.io/badge/PDF-Paper-EC1C24?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://arxiv.org/pdf/2608.10286)
&nbsp;
[![HF Model](https://img.shields.io/badge/HF_Model-TRACE--GS-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/linlianjiang/trace-gs)

</div>

This branch holds the training and evaluation code. TRACE-GS trains a LoRA adapter on a frozen video-diffusion restorer
in two stages:

- **Stage 1 (warm-up).** One shared adapter learns to restore clips from both sparse-view renders (student) and
  dense-view renders (teacher).
- **Stage 2 (on-policy trajectory distillation).** The student runs its own denoising rollout from sparse-view renders,
  and the frozen teacher, conditioned on dense-view renders, supplies the target at every state the student visits.
- **Deployment.** Only the student is kept. Its restored renderings serve as pseudo-observations for 3DGS refinement.

## 🗓️ Release Plan

| Status | Item | Date |
|:---:|---|---|
| ✅ | Training & evaluation code | 2026.12.18 |
| ✅ | Stage 1 adapter on 🤗 [Hugging Face](https://huggingface.co/linlianjiang/trace-gs) | 2026.12.23 |
| ⏳ | Stage 2 adapter (on-policy trajectory distillation) | 2027.01 (after the [Compute Canada cluster shutdown](https://status.alliancecan.ca/view_incident?incident=1819), Dec 23 – Jan 5) |

You can also run Stage 2 (on-policy trajectory distillation) yourself from our Stage 1 adapter (see 4. Train below).

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 🚀 Quickstart

### 🛠️ 1. Installation

```bash
git clone -b code https://github.com/linlianjiang/trace-gs.git
cd trace-gs
# Python environment
conda create -n tracegs python=3.11 -y
conda activate tracegs
# Frozen restoration backbone: follow its README for requirements, CUDA extensions and checkpoints
# (CogVideoX-5b-I2V, restoration transformer, blip2-opt-2.7b, dinov2-with-registers-large, VGGT-1B)
git clone https://github.com/GVCLab/GSFixer.git third_party/backbone
# Extra packages (tested: Python 3.11, torch 2.5.1, diffusers 0.32.1, transformers 4.51.3; backbone commit 19e0216)
pip install -r requirements.txt
# Paths: edit env.sh; scripts/*.sh source it automatically
cp env.example.sh env.sh
```

### 🤗 2. Download the Pretrained Adapter

The Stage 1 adapter is a single `stage1_lora.safetensors` file (264 MB, fp32 LoRA weights φ). The Stage 2 adapter
(`lora_ema.safetensors`, used by the evaluation commands below) will follow in January 2027.

```bash
hf download linlianjiang/trace-gs stage1_lora.safetensors --local-dir checkpoints/tracegs
```

### ⚡ 3. Evaluate

Sparse-view protocol: every scene is evaluated separately at 3, 6 and 9 input views (30K 3DGS iterations with
restorations at 7K / 17K / 27K, then rendering and metrics). The test views are every 8th image, and the K input views
are spread over the rest. A dataset's result is the mean over its scenes for each number of views. One run needs about
50 GB of GPU memory; finished runs are skipped when a command is re-run.

Datasets (set their locations in `env.sh`):

- **DL3DV-Benchmark** → `DL3DV_ROOT`: [Hugging Face](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) (gated: accept
  the terms and log in); `python datagen/stage_dl3dv.py configs/scenes_dl3dv_benchmark.txt` downloads the 28 evaluation scenes
- **Mip-NeRF 360** → `MIP360_ROOT`: [project page](https://jonbarron.info/mipnerf360/)
  ([360_v2.zip](http://storage.googleapis.com/gresearch/refraw360/360_v2.zip))
- **NeRFBusters** → `NERFBUSTERS_ROOT`: [repository](https://github.com/ethanweber/nerfbusters) (see its dataset download
  instructions)

```bash
# DL3DV-Benchmark: the 28 evaluation scenes, at 3 / 6 / 9 input views (one scene per GPU)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_dataset.sh checkpoints/tracegs/lora_ema.safetensors $DL3DV_ROOT out/tracegs/dl3dv \
  configs/scenes_dl3dv_benchmark.txt
python tools/summarize.py out/tracegs/dl3dv
# Mip-NeRF 360: all scenes
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_dataset.sh checkpoints/tracegs/lora_ema.safetensors $MIP360_ROOT out/tracegs/mip360
python tools/summarize.py out/tracegs/mip360
# NeRFBusters: all scenes
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_dataset.sh checkpoints/tracegs/lora_ema.safetensors $NERFBUSTERS_ROOT out/tracegs/nerfbusters
python tools/summarize.py out/tracegs/nerfbusters
# Baseline: the same pipeline without the adapter (here on Mip-NeRF 360)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_dataset.sh none $MIP360_ROOT out/baseline/mip360
# One scene, one setting
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_scene.sh checkpoints/tracegs/lora_ema.safetensors $MIP360_ROOT/garden 3 out/garden_3v
```

### 🏋️ 4. Train

`scripts/train.sh` runs both stages on one node with 4 × 80 GB GPUs (via `torchrun`). Both stages use AdamW with a
learning rate of 1 × 10<sup>-5</sup> (linear warm-up), batch size 2 per GPU, λ<sub>align</sub> = 1 and
λ<sub>ret</sub> = 0.15.

```bash
# Stage 1 (500 iterations) then Stage 2 (2000 iterations)
bash scripts/train.sh
# Only Stage 2
bash scripts/train.sh S2
```

To run Stage 2 from our Stage 1 adapter instead of training Stage 1 yourself:

```bash
source env.sh
mkdir -p $TRACEGS_RUNS/stage1/ckpt/step_00500
cp checkpoints/tracegs/stage1_lora.safetensors $TRACEGS_RUNS/stage1/ckpt/step_00500/lora.safetensors
bash scripts/train.sh S2
```

| stage | iterations | output |
|---|---|---|
| 1: role-predictor warm-up | 500 | `$TRACEGS_RUNS/stage1/ckpt/step_00500/lora.safetensors` (φ) |
| 2: on-policy trajectory distillation | 2000 | `$TRACEGS_RUNS/stage2/ckpt/step_02000/lora_ema.safetensors` (deployed) |

Further settings:

- **Sampling.** Every batch item is drawn by trajectory kind (ellipse / real-camera windows / interp = 0.15 / 0.75 / 0.10), then by
  on-policy snapshot (7K / 17K / 27K = 0.4 / 0.4 / 0.2).
- **Stage 1.** Caption dropout (p = 0.1) replaces the caption with an all-zero embedding; the mask is shared by the two
  roles. The teacher-role pass and L<sub>align</sub> run on one sample per GPU.
- **Stage 2.** The student rolls out 10 states resampled from the 50-step deployment schedule (CFG 6). At every state,
  L<sub>traj</sub> is the MSE between the student's and the frozen teacher's velocities, and L<sub>ret</sub> is the MSE
  between their token-wise ℓ<sub>2</sub>-normalised reference cross-attention responses in the final block; the loss is
  L<sub>traj</sub> + λ<sub>ret</sub> L<sub>ret</sub>, averaged over the states. On two of the ten states the supervised
  branch is the negative prompt. The first 100 iterations use linear learning-rate warm-up; the EMA decay is 0.99.

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 🙏 Acknowledgements

This code builds on [GSFixer](https://github.com/GVCLab/GSFixer), [CogVideoX](https://github.com/zai-org/CogVideo),
[diffusers](https://github.com/huggingface/diffusers), [PEFT](https://github.com/huggingface/peft),
[VGGT](https://github.com/facebookresearch/vggt) and [DINOv2](https://github.com/facebookresearch/dinov2), and uses
[Mip-NeRF 360](https://jonbarron.info/mipnerf360/), [Nerfbusters](https://github.com/ethanweber/nerfbusters) and
[DL3DV-10K](https://github.com/DL3DV-10K/Dataset). Their licenses and terms of use apply.

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 📝 Citation

```bibtex
@article{jiang2026tracegs,
  title   = {TRACE-GS: On-Policy Trajectory Distillation with Privileged Geometric Conditioning for Sparse-View 3DGS Restoration},
  author  = {Jiang, Linlian and Xi, Yuchen and Pinon, Sadman Rakib and Yang, Ruigang and Wang, Yang and Zuo, Xinxin},
  journal = {arXiv preprint arXiv:2608.10286},
  year    = {2026}
}
```

<p align="center"><img src="assets/section-divider.svg" alt="" width="100%" height="4" /></p>

## 📄 License

The code is released under the [MIT License](LICENSE). The pretrained adapter builds on CogVideoX-5B-I2V and follows the
[CogVideoX License](https://huggingface.co/THUDM/CogVideoX-5b-I2V/blob/main/LICENSE).
