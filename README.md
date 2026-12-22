# SkPr

![SkPr pipeline: unsupervised anticipatory pre-training, and downstream tasks](illustrations/IllustrationConcept.jpg)

**Sk**eleton **Pr**ediction. Implementation of [Improving Skeleton Representations for Anticipation through Feature-Space Self-Supervised Pre-Training](https://openaccess.thecvf.com/content/ACCV2026/html/Lorenzo-Louis_Improving_Skeleton_Representations_for_Anticipation_through_Feature-Space_Self-Supervised_Pre-Training_ACCV_2026_paper.html) (ACCV 2026).

SkPr uses a three-stage pipeline on 2D or 3D skeleton sequences:

1. **Backbone** : encodes clips `[B, T, J, C]` into representations `[B, T, J, D]` (or `[B, T, D]` after pooling). Using different existing backbones (please refer to original papers and implementations for details)
2. **APT** : predicts future backbone embeddings from partially observed clips.
3. **Downstream head** : linear / MLP classification for early action recognition (EAR), or 3D lift for motion forecasting.

All training and evaluation scripts are driven by YAML configs under `configs/`. Override any field at runtime with `-O key/subkey=value`.

---

## Table of contents

- [Installation](#installation)
- [Data preparation](#data-preparation)
- [Quick start (released checkpoints)](#quick-start-released-checkpoints)
  - [Reproducing the linear-evaluation table](#reproducing-the-linear-evaluation-table)
- [Training pipeline](#training-pipeline)
  - [1. Backbone](#1-backbone)
  - [2. Anticipatory Pre-Training](#2-anticipatory-pre-training)
  - [3.1 Early action recognition (EAR)](#31-early-action-recognition-ear)
  - [3.2 3D motion forecasting](#32-3d-motion-forecasting)
- [Foresight analysis tool](#foresight-analysis-tool)
- [External dependencies](#external-dependencies)
- [Citation](#citation)

---

## Installation

Run all commands from the **repository root**.

### Environment

The project targets **Python 3.10+** with **PyTorch** and a CUDA-capable GPU. A typical setup:

```bash
conda create -n skpr python=3.10 -y
conda activate skpr

# Install PyTorch for your CUDA version (example: CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

pip install einops timm tqdm pyyaml millify wandb matplotlib sympy
```

For future motion recovery MotionBERT and siMLPe are copied under `external/` (not git submodules). For MotionBERT data preprocessing or MPJPE evaluation, also install its dependencies:

```bash
pip install -r external/MotionBERT/requirements.txt
```

---

## Data preparation

Expected layout under `./data/` (paths are set in the YAML configs):

| Dataset | Format | Config path(s) | How to obtain |
|---------|--------|----------------|---------------|
| **NTU-RGB+D 60 (2D)** | HRNet pickle | `./data/NTU2D/ntu60_hrnet.pkl` | [MotionBERT action recognition docs](https://github.com/Walter0807/MotionBERT/blob/main/docs/action.md) : download `ntu60_hrnet.pkl` (HRNet 2D keypoints) |
| **NTU-RGB+D 60 (3D)** | InfoGCN `.npy` + labels | `./data/NTU-RGB-D-60-AGCN/xsub/` | [InfoGCN++](https://github.com/stnoah1/infogcn2) `ntu_gendata.py` (pad, center, rotate) |
| **Human3.6M** | MotionBERT clips | `./data/MB3D_f243s81/H36M-SH/` | [MotionBERT pose3d docs](external/MotionBERT/docs/pose3d.md) |
| **AMASS** | MotionBERT clips | `./data/MB3D_f243s81/AMASS/` | [MotionBERT pretrain docs](external/MotionBERT/docs/pretrain.md) |
| **H36M MPJPE metadata** | Camera pkl | `./data/motion3d/h36m_sh_conf_cam_source_final.pkl` | MotionBERT evaluation bundle |
| **HUI360** | Pickled clips | `./data/Hui360/` | Pre-pickled files on [Hugging Face](https://huggingface.co/datasets/rlorlou/SkPr-HUI360/tree/main) |

For H36M and AMASS, use the scripts and instructions of MotionBERT, see in `external/MotionBERT/tools/` (`convert_h36m.py`, `convert_amass.py`, etc.).

**Partial observation (for early action recognition):** all loaders support `observe_ratio` (fraction of frames visible) and `partial_padding` (`repeat`, `zero`, etc.) so models can be trained and evaluated with incomplete clips.

---

## Quick start (released checkpoints)

Pretrained weights are hosted on Hugging Face at [rlorlou/SkPr-Weights](https://huggingface.co/rlorlou/SkPr-Weights). Once downloaded, place them under `./checkpoints/` (not tracked in git):

```
checkpoints/
├── apt/
│   ├── dste_apt_ntu.pth                    # DSTE + APT trained on NTU60-XSub
│   ├── dstformer_apt_ntu.pth               # MotionBERT + APT trained on NTU60-XSub
│   └── dstformer_apt_ood.pth               # MotionBERT + APT trained on H36M + AMASS
├── backbones/
│   ├── mb48_base_latest_epoch.bin          # MotionBERT DSTFormer backbone (pretrained on H36M + AMASS from Zhu et al. original code, modified to have sequence length of 48 instead of 243)
│   ├── mb_poseh36m_latest_epoch.bin        # MotionBERT DSTFormer backbone (pretrained on H36M + AMASS and finetuned for H36M pose estimation copied from Zhu et al. original checkpoint)
│   └── ntu60_xs_joint_dste.pth.tar         # DSTE backbone (pretrained on NTU60-XSub, checkpoint from Wang et al.)
├── downstream/
│   ├── dste_apt_ntu_downstream.pth.tar     # Full model (backbone + APT + head): Ours w/ DSTE, APT (NTU)
│   ├── dste_base_downstream.pth.tar        # Full model: DSTE baseline (no APT)
│   ├── dstformer_apt_ntu_downstream.pth.tar   # Full model: Ours w/ MotionBERT, APT (NTU)
│   ├── dstformer_apt_ood_downstream.pth.tar   # Full model: Ours w/ MotionBERT, APT (OOD)
│   └── dstformer_base_downstream.pth.tar      # Full model: MotionBERT baseline (no APT)
├── eval_heads/
│   ├── dste_eval_head_100.pth.tar          # DSTE head trained at 100% observe (for `-eph` during APT training)
│   └── dstformer_mb48_eval_head_100.pth.tar   # MotionBERT head trained at 100% observe (for `-eph` during APT training)
└── motion_prediction
    ├── dstformer_apt_h36m_motion_prediction.pth  # MotionBERT h36m backbone after APT training to be used for motion prediction evaluations
    ├── gt
    │   └── simlpe17_gt_e50.pth              # siMPLe checkpoint trained for motion prediction from ground truth H36M 3D-skeletons
    └── oracle
        └── simlpe17_oracle_e50.pth          # siMPLe checkpoint trained for motion prediction from MotionBERT-lifted (2D to 3D) H36M 2D-skeletons
```

**Evaluate a downstream (action-recognition) checkpoint** (no training):

```bash
python downstream_ear.py \
  -cp configs/downstream/dstformer_apt_ntu.yaml \
  -r checkpoints/downstream/dstformer_apt_ntu_downstream.pth.tar \
  -e
```

### Reproducing the linear-evaluation table

The `downstream/` checkpoints above reproduce Top-1 accuracy (%) on NTU60-XSub as follow. **APT** denotes anticipatory pre-training, **(OOD)** means APT was trained on H36M + AMASS, **(NTU)** means it was trained on NTU60-XSub.

| Method | 2D/3D | APT | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|---|---|
| DSTE | 3D | ✗ | 29.65 | 60.95 | 74.81 | 80.45 | 80.66 |
| Ours w/ DSTE | 3D | ✓ (NTU) | 31.92 | 63.83 | 76.50 | 81.50 | 82.60 |
| MotionBERT | 2D | ✗ | 26.12 | 57.27 | 69.53 | 72.97 | 73.12 |
| Ours w/ MotionBERT | 2D | ✓ (OOD) | 27.26 | 59.24 | 71.92 | 75.75 | 76.21 |
| Ours w/ MotionBERT | 2D | ✓ (NTU) | 31.24 | 64.21 | 73.28 | 77.02 | 77.46 |

| Row | Config (APT) | APT checkpoint | Config (downstream) | Downstream checkpoint |
|---|---|---|---|---|
| DSTE | – | – | `configs/downstream/dste_base.yaml` | `checkpoints/downstream/dste_base_downstream.pth.tar` |
| Ours w/ DSTE (NTU) | `configs/apt/dste_apt_ntu.yaml` | `checkpoints/apt/dste_apt_ntu.pth` | `configs/downstream/dste_apt_ntu.yaml` | `checkpoints/downstream/dste_apt_ntu_downstream.pth.tar` |
| MotionBERT | – | – | `configs/downstream/dstformer_base.yaml` | `checkpoints/downstream/dstformer_base_downstream.pth.tar` |
| Ours w/ MotionBERT (OOD) | `configs/apt/dstformer_apt_ood.yaml` | `checkpoints/apt/dstformer_apt_ood.pth` | `configs/downstream/dstformer_apt_ood.yaml` | `checkpoints/downstream/dstformer_apt_ood_downstream.pth.tar` |
| Ours w/ MotionBERT (NTU) | `configs/apt/dstformer_apt_ntu.yaml` | `checkpoints/apt/dstformer_apt_ntu.pth` | `configs/downstream/dstformer_apt_ntu.yaml` | `checkpoints/downstream/dstformer_apt_ntu_downstream.pth.tar` |

Evaluate any row with:

```bash
python downstream_ear.py -cp <Downstream Config> -r <Checkpoint> -e
# Example
python downstream_ear.py -cp ./configs/downstream/dstformer_apt_ntu.yaml -r ./checkpoints/downstream/dstformer_apt_ntu_downstream.pth.tar -e
```

Train your head (frozen backbone) from an APT checkpoint with:

```bash
python downstream_ear.py -cp <Downstream Config> --pretrained <APT Checkpoint>
# Example (-Ouse_shortcut_dataset=true to use preloading of embeddings to speed up training, and -uw to use wandb logging)
python downstream_ear.py -cp ./configs/downstream/dstformer_apt_ntu.yaml --pretrained ./checkpoints/apt/dstformer_apt_ntu.pth -Ouse_shortcut_dataset=true -uw
```

Train your head (frozen backbone) from an existing backbone with:

```bash
python downstream_ear.py -cp <Downstream Config> --pretrained <Backbone DSTE/DSTFormer/InfoGCN Checkpoint>
```

Train your head (with full fine-tuning of the backbone) by overriding the corresponding flag : `-Ofull_ft=backbone`

---

## Training pipeline

### 1. Backbone

Supported backbone architectures in SkPr:

| Backbone | Source | Notes |
|----------|--------|-------|
| `DSTFormer` | MotionBERT | Default; supports MotionBERT checkpoints |
| `DSTE` | FoundSkelModel-style | Separate checkpoint format (`state_dict`) |
| `InfoGCN` | InfoGCN | NTU/UCLA 3D; uses AGCN joint graphs |

### 2. Anticipatory Pre-Training

It uses the class `DSTformerForesight`, `DSTEForesight`, or `InfoGCNForesight` with `fs_depth=0` (so it skips the instantiation and use of masked Transformer, which is not in the scope of this work), 
to predict future backbone embeddings while finetuning the corresponding student backbone. The teacher backbone stays frozen. 

```bash
python pretrain_apt.py \
  -cp configs/apt/dstformer_apt_ntu.yaml \
  -p checkpoints/backbones/mb48_base_latest_epoch.bin \
  -eph checkpoints/eval_heads/dstformer_mb48_eval_head_100.pth.tar \
  -uw
```

| Flag | Description |
|------|-------------|
| `-cp` | APT YAML config (under `configs/apt/`) |
| `-p` | **Required.** pre-trained backbone checkpoint (under `checkpoints/backbones/`) |
| `-eph` | Frozen classification head used for periodic downstream eval only during APT training (under `checkpoints/eval_heads/`) |
| `-r` | Resume from an APT checkpoint directory or `.pth` file (under `checkpoints/apt/`) |
| `-e` | Evaluate only (requires `-r`) |
| `-uw` | Enable Weights & Biases logging |

**Checkpoints** are saved next to the backbone directory:

- `checkpoints/apt/last_foresight_ckpt_*.pth` : latest epoch
- `checkpoints/apt/best_foresight_ckpt_*.pth` : best validation loss
- `checkpoints/apt/best_ds_ckpt_*.pth` : best downstream accuracy

During training, foresight validation loss and downstream classification accuracy (via the frozen `-eph` head) are logged every `downstream_eval_freq` epochs.

### 3.1 Early action recognition (EAR)

Trains a classification head on top of a frozen or fine-tuned backbone, optionally with foresight.


- From a backbone after APT
```bash
python downstream_ear.py -cp <Downstream Config> --pretrained <APT Checkpoint>
# Example (-Ouse_shortcut_dataset=true to use preloading of embeddings to speed up training, and -uw to use wandb logging)
python downstream_ear.py -cp ./configs/downstream/dstformer_apt_ntu.yaml --pretrained ./checkpoints/apt/dstformer_apt_ntu.pth -Ouse_shortcut_dataset=true -uw
```

- From a backbone (no APT)
```bash
python downstream_ear.py -cp <Downstream Config> --pretrained <Backbone DSTE/DSTFormer/InfoGCN Checkpoint>
# Example
python downstream_ear.py -cp ./configs/downstream/dstformer_base.yaml --pretrained ./checkpoints/backbones/mb48_base_latest_epoch.bin
```

To train your head with full fine-tuning of the backbone override the corresponding flag : `-Ofull_ft=backbone`

| Flag | Description |
|------|-------------|
| `-cp` | Action YAML config |
| `-p` | Backbone with or without APT checkpoint |
| `-r` | Resume full model (backbone + foresight + head) |
| `-e` | Evaluate only (requires `-r`) |
| `-uw` | WandB logging |
| `-Ouse_shortcut_dataset=true` | cache backbone representations once and train the head on cached features (much faster, only for frozen backbone) |

Output checkpoints are saved under `checkpoints/downstream/` as `last_classif_ckpt_*.pth.tar`.

### 3.2 3D motion forecasting

The `motion_prediction/` directory evaluates **foresight → 3D lift** on 243-frame H36M clips against siMLPe and MotionBERT repeat baselines (MPJPE at multiple horizons).
There is no specific training: backbones are evaluated as they are, before and after APT.

Quick eval:

```bash
python motion_prediction/downstream_mp.py -cp motion_prediction/mp_eval_h36m_l243.yaml
```

<details>
<summary>How to train siMPLe</summary>

We copied the code from **[siMLPe](https://github.com/dulucas/simlpe)** under `external/simlpe`

### Step A. Extract `.npz` training data

```bash
# GT 3D from pickle labels
python motion_prediction/extract_simlpe_data.py \
  -cp motion_prediction/simlpe_train.yaml \
  --variant gt

# Oracle 3D from DSTFormer lift (use the same backbone as at eval time)
python motion_prediction/extract_simlpe_data.py \
  -cp motion_prediction/simlpe_train.yaml \
  --variant oracle \
  -O oracle_backbone_ckpt=checkpoints/backbones/mb_poseh36m_latest_epoch.bin
```

Output: `./data/simlpe17/{gt,oracle}/{train,test}.npz`  
Each sample: input shape `(50, 51)`, target `(20, 51)` — 50 past frames × 17 joints × 3, 20 future frames.

### Step B. Train

```bash
python motion_prediction/train_simlpe17.py -cp motion_prediction/simlpe_train.yaml --variant gt --epochs 50
python motion_prediction/train_simlpe17.py -cp motion_prediction/simlpe_train.yaml --variant oracle --epochs 50
```
</details>


---

## Foresight analysis tool

`tools/foresight_analysis.py` compares foresight vs oracle backbone embeddings on NTU60 2D clips and writes multi-panel summary PNGs (2D/3D skeleton keyframes, PCA maps, L1 heatmaps, classification predictions).

```bash
python tools/foresight_analysis.py \
  -cp configs/apt/dstformer_apt_ntu.yaml \
  -Oforesight_args/fs_depth=0 \
  --foresight_ckpt checkpoints/apt/dstformer_apt_ntu.pth \
  --oracle_backbone_ckpt checkpoints/backbones/mb48_base_latest_epoch.bin \
  --oracle_head checkpoints/eval_heads/dstformer_mb48_eval_head_100.pth.tar \
  --baseline_head checkpoints/downstream/dstformer_base_downstream.pth.tar \
  --foresight_head checkpoints/downstream/dstformer_apt_ntu_downstream.pth.tar \
  --out_dir runs/foresight_analysis/ntu60_good_bad \
  --val-pass \
  --partial-load 0.01 \
  --good-samples \
  --bad-samples \
  --num_samples 16
```

Re-export specific validation indices with `--sample-ids 10322,16035`.


## External dependencies

SkPr builds on the great implementations of:

- **[MotionBERT](https://github.com/Walter0807/MotionBERT)**
- **[siMLPe](https://github.com/dulucas/simlpe)**
- **[InfoGCN](https://github.com/stnoah1/infogcn)**
- **[FoundSkelModel](https://github.com/wengwanjiang/FoundSkelModel)**

## Citation

If you use SkPr in your research, please cite:

```bibtex
@InProceedings{Lorenzo-Louis_2026_ACCV,
    author    = {Lorenzo-Louis, Raphael and Ivaldi, Serena and Luvison, Bertrand},
    title     = {Improving Skeleton Representations for Anticipation through Feature-Space Self-Supervised Pre-Training},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
    month     = {December},
    year      = {2026},
    pages     = {3721-3738}
}
```

Please also cite the relevant papers for the backbones and baselines you use.
