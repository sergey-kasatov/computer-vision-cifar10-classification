# CIFAR-10 Image Classification with ResNet50

Transfer learning project using ResNet50 pretrained on ImageNet to classify CIFAR-10 images into 10 categories. Two-phase training: frozen base (head only) followed by full fine-tuning.

**Test accuracy: 69.8%** on 10,000 unseen images.

## Project Overview

| | |
|---|---|
| Dataset | CIFAR-10 (60,000 images, 10 classes, 32x32 px) |
| Training data | 10,000 images (subset of 50,000) |
| Test data | 10,000 images |
| Base model | ResNet50 (pretrained ImageNet) |
| Framework | TensorFlow / Keras |
| Phase 1 val accuracy | 63% |
| Phase 2 val accuracy | 71% |
| Test accuracy | 69.8% |

## Dataset Classes

airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Project Structure

```
.
├── notebooks/
│   └── cifar10_resnet50_transfer_learning.ipynb   # Main notebook (9 sections)
├── report/
│   ├── cifar10_presentation.pptx   # Project slides (8 slides)
│   └── cifar10_project_report.pdf  # PDF report (notebook exported to PDF)
├── data/
│   └── demo/          # 10 real-world images for Section 9 demo (one per class)
├── models/            # Saved model weights (excluded from git - too large)
├── requirements.txt   # Python dependencies
├── .gitignore
└── README.md
```

## Environment Setup

Virtual environments must be created **locally on each machine**, not on the NAS.

### Windows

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

## Running the Notebook

1. Activate your local virtual environment
2. Navigate to the NAS project folder
3. Start Jupyter: `jupyter lab`
4. Open `notebooks/cifar10_resnet50_transfer_learning.ipynb`
5. Run all cells top to bottom (training takes ~20 minutes on CPU)

Section 9 (demo) can be run standalone after the model is saved - it loads `models/resnet50_cifar10_final.keras` and tests it on the images in `data/demo/`.

## Notebook Sections

| Section | Contents |
|---------|----------|
| 1 | Imports and setup |
| 2 | Load and explore CIFAR-10 dataset |
| 3 | Preprocessing (ResNet50 preprocess_input) |
| 4 | Model architecture (ResNet50 base + custom head) |
| 5 | Phase 1 - head training, base frozen |
| 6 | Phase 2 - fine-tuning, full model |
| 7 | Evaluation on test set (confusion matrix, classification report) |
| 8 | Summary and observations |
| 9 | Demo - predictions on real-world images |

## Key Results

- **Best classes**: automobile F1 0.82, ship F1 0.80, frog F1 0.75
- **Hardest classes**: cat F1 0.51, dog F1 0.60
- **Main confusions**: cat/dog both predicted as deer on grass backgrounds, airplane/ship (open horizon)
- **Overfitting**: visible from epoch 2 of Phase 2 (val loss rises, train loss keeps falling)
- **Demo**: 8/10 correct on real-world images (cat and dog both misclassified as deer)

## Notes

- Model weights (`*.keras`) are excluded from git - file is ~100 MB
- HTML and PDF exports are excluded from git - generated files
- Virtual environments are local (not on NAS)
- Project files are on NAS (shared between Windows and Mac)

**Author**: Sergey Kasatov | **Date**: May 2026
