# Early Prediction of Cybersickness from EEG in Immersive VR

Official code for the ICME 2026 paper:

> **Early Prediction of Cybersickness from EEG in Immersive VR**
> Ömer Sabri Emeksiz, Yücel Yemez, Engin Erzin, Tevfik Metin Sezgin
> KUIS AI Center, Department of Computer Engineering, Koç University
> *IEEE International Conference on Multimedia and Expo (ICME) 2026*

---

## Overview

We introduce an EEG-based framework for **early prediction of cybersickness** in immersive VR. Instead of detecting symptoms reactively after onset, we pose the problem as a binary sequence forecasting task: given a short history of multichannel EEG, predict whether cybersickness will occur within a defined future horizon.

Formally, given an EEG history of duration T_h (input windows), the model predicts a binary label y_f = 1 if any future window within a horizon T_f is labeled cybersick (score ≥ τ = 0.2). We study configurations with T_h ∈ {9, 12, 15} s and T_f ∈ {30, 45, 60} s.

To overcome data scarcity, we benchmark three **EEG foundation models** against five strong **task-specific baselines** under 5-fold leave-one-subject-out (LOSO) cross-validation, reporting Accuracy, AUROC, and AUPRC averaged over three random seeds.

---

## Models

### EEG Foundation Models (linear probing — frozen encoder + 2-layer MLP head)

| Model | Config | Pretrained On |
|---|---|---|
| [CBraMod](https://github.com/WenzhengTang/CBraMod) | `configs/finetune_cbramod.yaml` | TUH EEG Corpus |
| [LaBraM](https://github.com/935963004/LaBraM) | `configs/finetune_labram.yaml` | Large-scale EEG |
| [BIOT](https://github.com/ycq091044/BIOT) | `configs/finetune_biot.yaml` | SHHS / PhysioNet |

### Task-Specific Baselines (trained end-to-end)

| Model | Config |
|---|---|
| SPaRCNet | `configs/sparcnet.yaml` |
| ContraWR | `configs/contrawr.yaml` |
| CNN-Transformer | `configs/cnn_transformer.yaml` |
| FFCL | `configs/ffcl.yaml` |
| ST-Transformer | `configs/st_transformer.yaml` |

We keep each model's original architecture by using public code and released weights when available, and otherwise re-implementing it in our codebase.

---

## Repository Structure

```
early-cybersickness-prediction/
├── configs/            # YAML configuration files for all 8 models
├── data/
│   └── ETH/            # ETH dataset preprocessing and PyTorch dataset classes
├── models/
│   ├── unsupervised/   # CBraMod, LaBraM, BIOT backbone definitions
│   └── downstream/     # Fine-tuned wrappers and baseline model definitions
├── tasks/              # PyTorch Lightning training modules
├── scripts/            # Training and fine-tuning entry-point scripts
├── utils/              # Metrics, folding, reporting, checkpoints, seeds, etc.
├── jobs/               # Example SLURM batch scripts (adapt before submitting)
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/omeremeksiz/early-cybersickness-prediction.git
cd early-cybersickness-prediction

conda create -n early-cybersickness-prediction python=3.10 -y
conda activate early-cybersickness-prediction

pip install -r requirements.txt
```

The `requirements.txt` uses a CUDA 12.9 PyTorch index by default. If your CUDA version differs, update the `--extra-index-url` line in `requirements.txt` with the appropriate URL from https://pytorch.org/get-started/locally/.

---

## Dataset Preparation

We use the publicly available EEG cybersickness dataset from:

> Demirel et al., "Beyond Subjectivity: Continuous Cybersickness Detection using EEG-based Multitaper Spectrum Estimation," *IEEE TVCG*, 2025.

**Download:** https://drive.google.com/drive/folders/1ijWfyNYktqKV0ACpgCNOLuhJf8YsWYfB

Download the dataset and place each participant's folder under `data/ETH/raw/`. Then run preprocessing:

```bash
python -m data.ETH.preprocessing_eth \
    --data_dir data/ETH/raw \
    --out data/ETH/processed_eeg_dataset.npz
```

This produces `data/ETH/processed_eeg_dataset.npz` containing per-subject EEG windows of shape `(N, 24, 300)` at 100 Hz (3 s windows), aligned cybersickness scores, and participant/session identifiers.

---

## Pretrained Checkpoints

Download pretrained weights from the official sources and place them under `outputs/checkpoints/`:

| Model | Download | Expected path |
|---|---|---|
| CBraMod | https://huggingface.co/weighting666/CBraMod/tree/main | `outputs/checkpoints/cbramod.pth` |
| LaBraM | https://github.com/935963004/LaBraM/tree/main/checkpoints | `outputs/checkpoints/labram.pth` |
| BIOT (PREST-SHHS) | https://github.com/ycq091044/BIOT/tree/main/pretrained-models | `outputs/checkpoints/biot_prest_shhs.ckpt` |

The `model.pretrained_path` field in each fine-tuning config points to these paths by default. Update them if you store checkpoints elsewhere.

---

## Running Experiments

All scripts read hyperparameters from their corresponding YAML config. Use the `CONFIG_PATH` environment variable to override the default config path.

### Foundation model fine-tuning (linear probing)

```bash
python scripts/finetune_cbramod.py
python scripts/finetune_labram.py
python scripts/finetune_biot.py
```

### Task-specific baselines

```bash
python scripts/train_sparcnet.py
python scripts/train_contrawr.py
python scripts/train_cnn_transformer.py
python scripts/train_ffcl.py
python scripts/train_st_transformer.py
```

### Overriding the config

```bash
CONFIG_PATH=configs/finetune_cbramod.yaml python scripts/finetune_cbramod.py
```

### Selected hyperparameters (Table II in the paper)

| Model | lr | Weight decay | Patience |
|---|---|---|---|
| CNN-Transformer | 5×10⁻⁴ | 5×10⁻² | 10 |
| SPaRCNet | 5×10⁻⁴ | 5×10⁻² | 8 |
| ContraWR | 5×10⁻⁴ | 1×10⁻² | 10 |
| FFCL | 1×10⁻⁴ | 1×10⁻² | 12 |
| ST-Transformer | 1×10⁻⁴ | 5×10⁻³ | 10 |
| BIOT | 2×10⁻⁴ | 1×10⁻³ | 14 |
| LaBraM | 1×10⁻³ | 1×10⁻³ | 8 |
| CBraMod | 3×10⁻⁴ | 1×10⁻³ | 12 |

These are already set in the provided configs.

---

## Evaluation

Each script runs 5-fold LOSO cross-validation over 3 random seeds (seeds 42, 43, 44 by default) and writes results to `outputs/reports/`:

- `<model>_metrics.yaml` — per-seed and aggregate Accuracy / AUROC / AUPRC
- `<model>_metadata.yaml` — fold plans and per-fold sample statistics

The 5 subject-wise fold assignments are fixed (see `utils/folds.py` and Table I in the paper) to ensure comparability across models.

---

## SLURM Job Scripts

Reference scripts in `jobs/` are provided as templates. Before submitting, update the cluster-specific fields:

```bash
# In each .sh file:
#SBATCH --account=<your_account>
#SBATCH --partition=<your_partition>
#SBATCH --chdir=/path/to/early-cybersickness-prediction
conda activate early-cybersickness-prediction
```

Then submit with, e.g.:

```bash
sbatch jobs/run_finetune_cbramod.sh
sbatch jobs/run_sparcnet_train.sh
```

---

## WandB Logging

WandB logging is **disabled by default** in all configs (`wandb.enabled: false`). To enable it:

1. `export WANDB_API_KEY=<your_key>`
2. Set `wandb.enabled: true` in the relevant config file
3. Optionally set `WANDB_MODE=offline` to sync later

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{emeksiz2026cybersickness,
  title     = {Early Prediction of Cybersickness from {EEG} in Immersive {VR}},
  author    = {Emeksiz, {\"O}mer Sabri and Yemez, Y{\"u}cel and Erzin, Engin and Sezgin, Tevfik Metin},
  booktitle = {Proceedings of the IEEE International Conference on Multimedia and Expo (ICME)},
  year      = {2026},
}
```

---

## License

This repository is released under the MIT License.

The pretrained model weights (CBraMod, LaBraM, BIOT) are subject to their respective upstream licenses. Please consult the linked repositories before using them in commercial settings.
