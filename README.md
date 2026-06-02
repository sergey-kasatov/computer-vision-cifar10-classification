# CIFAR-10 ResNet50 Transfer Learning Experiments

Transfer learning project using ResNet50 pretrained on ImageNet to classify CIFAR-10 images into 10 categories. Two-phase training: frozen base (head only) followed by full fine-tuning. Includes systematic experiments on dataset size, data augmentation, learning rate scheduling, and partial unfreezing.

**Best result: 82.7%** test accuracy (Best 50K model: Aug + LR Scheduler).

## Project Overview

| | |
|---|---|
| Dataset | CIFAR-10 (60,000 images, 10 classes, 32×32 px) |
| Base model | ResNet50 (pretrained ImageNet) |
| Framework | TensorFlow 2.15 / Keras |
| Baseline training data | 10,000 images |
| Baseline test accuracy | 66.0% |
| Best test accuracy | 82.7% (50K + Aug + LR Scheduler) |
| GPU | NVIDIA RTX 3070 Laptop (WSL2) |

## Dataset Classes

airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Results Preview

### All Models — Accuracy & Training Time
![All models comparison](assets/05_all_models_comparison.png)

### Individual Improvement Tests
![Individual tests 10K](assets/03_individual_tests_10k.png)
![Individual tests 50K](assets/04_individual_tests_50k.png)

### Grad-CAM — What Does the Model See?
![Grad-CAM Best 50K](assets/06_gradcam_best50k.png)

### Confusion Matrix — Best 50K Model
![Confusion matrix](assets/02_confusion_matrix_50k.png)

### Training History — Baseline 10K
![Training history](assets/01_training_history_10k.png)

## Project Structure

```
.
├── notebooks/
│   ├── 01_baseline_model.ipynb        # Sections 1–9:  baseline ResNet50 on 10K images
│   ├── 02_experiments.ipynb           # Sections 10–13: 50K retrain, comparison, Grad-CAM
│   └── 03_improved_models.ipynb       # Sections 14–16: improved models, final demo
├── data/
│   └── demo/                          # 10 real-world images (one per class)
├── models/                            # Saved model weights (not tracked in git)
│   └── checkpoints/                   # Phase-level checkpoints for resume support
├── presentations/                     # Project presentation slides
├── requirements.txt                   # Python dependencies (CPU and WSL2 GPU)
├── GPU_SETUP_WSL2.md                  # GPU setup guide for WSL2
├── .gitignore
└── README.md
```

## Notebooks

### 01_baseline_model.ipynb

Trains ResNet50 on 10,000 CIFAR-10 images using two-phase transfer learning.

| Section | Contents |
|---------|----------|
| 1 | Imports and setup (GPU auto-detection) |
| 2 | Checkpoint / resume system |
| 3 | Load and explore CIFAR-10 dataset |
| 4 | Preprocessing (ResNet50 preprocess_input) |
| 5 | Model architecture (ResNet50 base + custom head) |
| 6 | Phase 1 — head training, base frozen |
| 7 | Phase 2 — fine-tuning, full model |
| 8 | Evaluation (confusion matrix, classification report) |
| 9 | Demo — predictions on 10 real-world images |

### 02_experiments.ipynb

Extended experiments on dataset size. Requires notebook 01 to be run first.

| Section | Contents |
|---------|----------|
| 10 | Retrain on full 50,000 images |
| 11 | Comparison: 10K vs 50K (metrics, curves, confusion matrix) |
| 12 | Demo comparison: both models on same 10 real-world images |
| 13 | Grad-CAM: visualizing what the model looks at |

### 03_improved_models.ipynb

Systematic improvement experiments. Requires notebooks 01 and 02.

| Section | Contents |
|---------|----------|
| 14 | Improved model (Aug + LR Scheduler + Partial Unfreeze) — combined and individual tests |
| 15 | Final demo: all 4 models on same 10 real-world images + Grad-CAM |
| 16 | Full model comparison — all experiments |

## Key Results

| Model | Test Accuracy | vs Baseline 10K |
|---|---|---|
| Baseline 10K | 66.0% | — |
| Baseline 50K | 76.4% | +10.4 pp |
| Aug only 10K | 74.9% | +8.9 pp |
| LR Scheduler only 10K | 70.4% | +4.4 pp |
| Partial Unfreeze only 10K | 63.1% | -3.0 pp |
| Best combo 10K (Aug + LRS) | 76.9% | +10.8 pp |
| Aug only 50K | 80.6% | — |
| LR Scheduler only 50K | 82.0% | — |
| Partial Unfreeze only 50K | 68.9% | — |
| **Best combo 50K (Aug + LRS)** | **82.7%** | — |

**Key findings:**
1. Dataset size is the single most impactful variable — 5x more data = +10.4 pp
2. Augmentation + LR Scheduler together on 10K match the gain from 5x more data (+10.8 pp)
3. Partial Unfreeze alone hurts performance — too many trainable parameters relative to data size
4. LR Scheduler is more effective than Augmentation on 50K; reversed on 10K
5. Cat remains the hardest class across all models (32×32 resolution limitation)

## Environment Setup

Virtual environments must be created **locally on each machine**, not on the NAS.

### Windows — WSL2 GPU (RTX 3070)

See `GPU_SETUP_WSL2.md` for full CUDA/cuDNN setup instructions.

```bash
python3 -m venv ~/venvs/cv-cifar10-wsl
source ~/venvs/cv-cifar10-wsl/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Windows — CPU

```bash
python -m venv D:\-PROJECTS\venvs\cv_cifar10_win_venv
D:\-PROJECTS\venvs\cv_cifar10_win_venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Mac

```bash
python3 -m venv /Users/kasser/venvs/cv_cifar10_mac_venv
source /Users/kasser/venvs/cv_cifar10_mac_venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Notebooks

1. Activate your local virtual environment
2. Navigate to the NAS project folder: `cd /mnt/n/-LEARNING/--Portfolio/computer-vision-cifar10-classification`
3. Start Jupyter: `jupyter lab`
4. Run notebooks in order: `01` → `02` → `03`

The checkpoint system saves models and histories after every training phase. If the kernel crashes, re-run from the top — completed phases load from `models/checkpoints/` in seconds.

**Approximate training times (RTX 3070, WSL2):**
- Notebook 01: ~3 min
- Notebook 02: ~9 min
- Notebook 03: ~60 min (all experiments)

## Notes

- Model weights (`*.keras`) and checkpoints are not tracked in git (see `.gitignore`)
- Virtual environments are local to each machine (not on NAS)
- Project files are on NAS (shared between Windows and Mac)
- HTML exports of notebooks are in `notebooks/` folder

**Author**: Sergey Kasatov | **Date**: June 2026
