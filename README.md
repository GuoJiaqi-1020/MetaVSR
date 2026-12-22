<h1 align="center">
  <a href="https://guojiaqi-1020.github.io/MetaVSR/"><img src="docs/mark.svg" width="40" height="40" align="center" alt="MetaVSR logo"></a>
  [NeurIPS'26] MetaVSR
</h1>

<h3 align="center">Rate-Constrained Edge Metadata for Sender–Receiver Generative Video Super-Resolution</h3>

<p align="center">
  <strong>Jiaqi Guo<sup>1</sup>, Mingzhen Li<sup>1</sup>, Haohong Wang<sup>2</sup>, Aggelos K. Katsaggelos<sup>1</sup></strong><br>
  <sup>1</sup> Northwestern University &nbsp; · &nbsp; <sup>2</sup> TCL
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.23313"><img src="https://img.shields.io/badge/arXiv-2612.23313-b31b1b.svg" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2612.23313"><img src="https://img.shields.io/badge/Paper-PDF-green.svg" alt="Paper PDF"></a>
  <a href="https://neurips.cc/virtual/2026/poster/150084"><img src="https://img.shields.io/badge/NeurIPS-2026-blue.svg" alt="NeurIPS 2026"></a>
</p>

<p align="center">
  <strong><a href="https://guojiaqi-1020.github.io/MetaVSR/">🎬 Interactive demo</a></strong> &nbsp; · &nbsp;
  <a href="https://huggingface.co/Jacky1020/MetaVSR/tree/main/stage2">🤗 Model weights</a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/Jacky1020/MetaSPS">🏟️ MetaSPS dataset</a>
</p>

[Overview](#overview) · [Installation](#installation) · [Data and models](#data-and-models) · [MetaSPS](#metasps-dataset) · [Training](#training) · [Inference](#inference) · [Results](#results)

This is the official PyTorch implementation of **MetaVSR**. It transmits compact Canny edge metadata alongside a compressed video stream to guide one-step generative video super-resolution. The base video and metadata share a transmission budget: **R_total = R_video + R_meta**.

<p align="center">
  <img src="assets/sender_receiver.png" width="880" alt="The sender transmits a compressed base video and structural metadata under a shared transmission budget; the receiver reconstructs the high-resolution video.">
</p>

## Overview

MetaVSR encodes low-quality video and decoded edge metadata through the same native 3D VAE, then fuses their tokens inside a CogVideoX diffusion transformer. A sender-side patch selection strategy reserves metadata for regions with the largest mismatch between the HR source and bicubically upsampled LQ input. No additional conditioning branch is required.

<p align="center">
  <img src="assets/framework.png" width="490" alt="MetaVSR receiver: text, video, and structural metadata are encoded and jointly processed by the original diffusion transformer blocks.">
</p>

## Installation

Use Python 3.11, CUDA-enabled PyTorch, and FFmpeg. For MetaSPS source downloads, use FFmpeg 7+ with libx264 and AV1 decoding, and Node.js or Deno.

```bash
git clone https://github.com/GuoJiaqi-1020/MetaVSR.git
cd MetaVSR

conda create -n metavsr python=3.11 -y
conda activate metavsr

# CUDA 12.8 example; install a PyTorch build suitable for your GPU.
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r configs/requirements/train.txt
pip install --no-deps pyiqa==0.1.14.1
```

For inference only, use `configs/requirements/base.txt`. Install pyiqa separately as shown to preserve the required Transformers version.

## Data and models

The evaluation inputs and Stage 2 checkpoint reproduce the MetaVSR results in the baseline comparison of *Rate-Constrained Edge Metadata for Sender–Receiver Generative Video Super-Resolution* (NeurIPS 2026).

| Resource | Purpose | Download |
|---|---|---|
| HQ-VSR | Training | [link](https://drive.google.com/file/d/1a4-n8WpV8rJar5qOFJ0GyivhZCv5bCQD/view?usp=sharing) |
| DIV2K-HR | Training | [link](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip) |
| UDM10 | Evaluation | [link](https://huggingface.co/datasets/Jacky1020/MetaVSR-UDM10) · [source](https://github.com/psychopa4/PFNL#datasets) |
| SPMCS | Evaluation | [link](https://huggingface.co/datasets/Jacky1020/MetaVSR-SPMCS) · [source](https://github.com/jiangsutx/SPMC_VideoSR#spmcs-dataset) |
| YouHQ40 | Evaluation | [link](https://huggingface.co/datasets/Jacky1020/MetaVSR-YouHQ40) · [source](https://github.com/sczhou/Upscale-A-Video#%EF%B8%8F-youhq-dataset) |
| RealVSR | Evaluation | [link](https://huggingface.co/datasets/Jacky1020/MetaVSR-RealVSR) · [source](https://github.com/IanYeung/RealVSR#dataset) |
| MVSR4× | Evaluation | [link](https://huggingface.co/datasets/Jacky1020/MetaVSR-MVSR4x) · [source](https://github.com/HITRainer/EAVSR) |
| MetaSPS | Evaluation | [link](https://huggingface.co/datasets/Jacky1020/MetaSPS) · [source](https://huggingface.co/datasets/Jacky1020/MetaSPS/blob/main/source_clips.csv) |
| CogVideoX-2B | Stage 1 training | [link](https://huggingface.co/zai-org/CogVideoX-2b) |
| MetaVSR Stage 1 | Stage 2 training | [link](https://huggingface.co/Jacky1020/MetaVSR/tree/main/stage1) |
| MetaVSR Stage 2 | Inference | [link](https://huggingface.co/Jacky1020/MetaVSR/tree/main/stage2) |

The evaluation inputs pair compressed low-resolution videos with frame-aligned edge metadata. The published rates count the H.264 video and the JBIG2 edge bitstreams in bytes. For MetaSPS, the video size is measured before adding noise and blur.

## MetaSPS dataset

For copyright reasons, the script rebuilds the clips from their source videos. It defaults to the paper’s MetaVSR setting (light noise, 50% of the reference LR bitrate and 10% edge selection).

```bash
python -m pip install -U 'yt-dlp[default]'
python scripts/prepare_metasps.py
```

Section 4 of the paper describes varying QP. The release sets the H.264 target bitrate directly, so `--video-level 25` targets 25% of the reference LR bitrate. Source re-encoding and regenerated noise can slightly affect scores. [Baseline video and edge sizes per clip](https://huggingface.co/datasets/Jacky1020/MetaSPS/blob/main/rates/baseline.csv)

<sub>For reproducibility (Table 1 in the paper), we provide the <a href="https://drive.google.com/file/d/1X548IU5EnI-gEwTKzPocycCLQ5djiYBj/view?usp=sharing">LR clips</a> and an <a href="https://drive.google.com/file/d/1Gsp5gQCCpTFJ63P87bt1_LN5UfZOC1Cz/view?usp=sharing">HR backup</a> in case a source video becomes unavailable.</sub>

## Training

Extract HQ-VSR and DIV2K-HR under `datasets/train/` and place CogVideoX-2B in `pretrained_models/CogVideoX-2B/`. Training settings are in [stage1.yaml](configs/stage1.yaml) and [stage2.yaml](configs/stage2.yaml).

```bash
# Prepare training manifests
python scripts/make_manifest.py --input datasets/train/HQ-VSR --root datasets/train --output datasets/train/HQ-VSR.txt --kind video
python scripts/make_manifest.py --input datasets/train/DIV2K_train_HR --root datasets/train --output datasets/train/DIV2K_train_HR.txt --kind image

# Stage 1 and checkpoint export (set STAGE1_TRAINING_CHECKPOINT to the directory from your run)
accelerate launch --config_file configs/accelerate.yaml train.py --config configs/stage1.yaml
python scripts/export_checkpoint.py --checkpoint "${STAGE1_TRAINING_CHECKPOINT:?set the checkpoint directory}" --base pretrained_models/CogVideoX-2B --output pretrained_models/MetaVSR-stage1

# Stage 2
accelerate launch --config_file configs/accelerate.yaml train.py --config configs/stage2.yaml
```

## Inference

Download the Stage 2 model and UDM10 inputs from the repository root.

```bash
hf download Jacky1020/MetaVSR --include 'stage2/*' --local-dir pretrained_models/MetaVSR
hf download Jacky1020/MetaVSR-UDM10 --repo-type dataset --local-dir datasets/test/UDM10
```

Extract `UDM10/GT-Video/` from the [UDM10 archive](https://huggingface.co/datasets/Shilin-LU/SR_data/resolve/main/UDM10.zip) into `datasets/test/`. Run the receiver and save predictions and scores to `outputs/benchmarks/UDM10/`.

```bash
python scripts/validate_benchmarks.py --model pretrained_models/MetaVSR/stage2 --datasets UDM10
```

For SPMCS, YouHQ40, RealVSR and MVSR4x, substitute the dataset name and extract its `GT-Video/` directory from the [corresponding reference archive](https://huggingface.co/datasets/Shilin-LU/SR_data/tree/main). For locally prepared MetaSPS inputs, use `--datasets MetaSPS`.

For the paper comparison, use `metrics.json` in the output directory. Tiled predictions are scored before conversion to 8-bit PNG, so rescoring the saved frames can give slightly different values.

## Results

### 🎥 Interactive video comparisons

Open the [interactive demo](https://guojiaqi-1020.github.io/MetaVSR/) to compare the LR input, MetaVSR 4× reconstruction and original HR reference across five clips. Drag the divider while the video plays, or pause and turn on **Edge overlay** to inspect the transmitted contours.

<p align="center">
  <a href="https://guojiaqi-1020.github.io/MetaVSR/"><img src="docs/media/comparison.jpg" width="880" alt="Alpine village from YouHQ40. The left half shows the LR input and the right half shows the MetaVSR 4× reconstruction."></a>
</p>

### 🔍 Qualitative results

Visual comparisons with other generative VSR models highlight MetaVSR's recovery of fine structures.

<p align="center">
  <img src="assets/visual_comparison_1.png" width="100%" alt="First qualitative comparison from the MetaVSR paper.">
  <img src="assets/visual_comparison_2.png" width="100%" alt="Second qualitative comparison from the MetaVSR paper.">
</p>

The edge overlays below show how reconstructed contours closely follow the transmitted metadata, even under strong input degradation.

<p align="center">
  <img src="assets/demo.png" width="100%" alt="Football and tennis reconstructions with transmitted edge overlays showing alignment between restored contours and metadata.">
</p>

## Acknowledgements

Our implementation builds on [DOVE](https://github.com/zhengchen1999/DOVE), [CogVideoX](https://github.com/THUDM/CogVideo), [Diffusers](https://github.com/huggingface/diffusers), and [BasicSR](https://github.com/XPixelGroup/BasicSR). Evaluation uses [pyiqa](https://github.com/chaofengc/IQA-PyTorch). We thank the authors for making their work available.
