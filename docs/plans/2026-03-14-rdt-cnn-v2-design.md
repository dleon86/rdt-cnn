# RDT-CNN v2 Design Document

**Date:** 2026-03-14
**Status:** Approved
**Goal:** Portfolio-quality ML project — predict antigen concentrations from lateral flow assay smartphone images.

## Background

Original master's project achieved 35% accuracy (classification, CrossEntropyLoss) and 46.8% accuracy (regression, HuberLoss) on ~1,916 Quidel LFA images across 12 dilution levels (0–10 ng/mL). Preprocessing has since been improved but not yet trained on.

## Dataset

- **Quidel:** ~1,916 smartphone images of bare LFA strips, 12 known antigen concentrations (2x serial dilution), deliberately oversampled near limit of detection. Preprocessed images in `data/preprocessed_quidel_images/`.
- **Access Bio:** LFA strips in cartridges (shadow artifacts), same concentration protocol. For generalization testing.
- Both datasets created by the author in a research lab with known ground-truth calibration dilutions.

## Project Structure

```
v2/
├── configs/                  # YAML experiment configs
├── data/
│   └── datasets.py           # Dataset classes
├── models/
│   ├── cnet.py                # Original CNet (refactored)
│   ├── resnet_backbone.py     # Pretrained ResNet-18
│   └── heads.py               # Classification, regression, ordinal heads
├── training/
│   ├── trainer.py             # Unified trainer
│   ├── losses.py              # CE, Huber, CORAL ordinal
│   └── metrics.py             # Accuracy metrics
├── scripts/
│   ├── train.py               # Config-driven training entry point
│   ├── evaluate.py            # Model evaluation
│   └── preprocess.py          # Wrapper for existing preprocessing
├── utils/
│   └── logging.py             # W&B integration
└── results/                   # Auto-populated per experiment
```

## Three Loss Strategies

### 1. Classification (CrossEntropyLoss)
- 12-class output with class weights for imbalance
- Metrics: top-1 accuracy, within-1-class accuracy

### 2. Regression (HuberLoss)
- Single scalar output, log2-transformed concentrations
- Metrics: MAE, RMSE, 20% relative error threshold

### 3. Ordinal Regression (CORAL)
- K-1 binary sigmoid outputs: "is concentration > level k?"
- Sum of K-1 binary cross-entropy losses
- Metrics: exact match, within-1-class, MAE on predicted rank
- Theoretically best fit: respects ordering without assuming smooth continuity

## Model Architectures

1. **CNet** — original custom CNN (baseline for preprocessing comparison)
2. **ResNet-18** — ImageNet-pretrained, differential LR fine-tuning
3. **EfficientNet-B0** — phase 3, better fine-grained features
4. **DeiT-Tiny** — phase 3 stretch goal, attention visualization

### Input Resolution
- 224x896 (preserving strip aspect ratio) for CNN-based models
- 224x224 for DeiT (transformer positional encoding constraint)
- Strip images are naturally long; rotated sideways in photos

## Training Configuration

- **Optimizer:** AdamW
- **LR:** 1e-4 (frozen backbone), 1e-5 (unfrozen)
- **Batch size:** 16
- **Epochs:** 50 with early stopping (patience=10)
- **Validation:** 5-fold stratified cross-validation
- **Augmentation:** horizontal flip, slight rotation, brightness/contrast jitter (domain-aware — no vertical flip)
- **Hardware:** GTX 1650 Ti (4GB VRAM), 32GB RAM

## Three Phases

### Phase 1: Optimize on Quidel
1. Train original CNet on new preprocessed images → isolate preprocessing improvement
2. Train ResNet-18 with all 3 loss strategies → find best loss formulation
3. Hyperparameter tuning with W&B sweeps on best combo

### Phase 2: Generalize to Access Bio
1. Fine-tune best Quidel model on Access Bio
2. Cross-dataset evaluation (train on one, test on other)
3. Analyze what transfers and what doesn't (bare strips vs cartridge)

### Phase 3: Architecture Exploration
1. EfficientNet-B0 and DeiT-Tiny with best loss strategy
2. Attention map visualizations
3. Final comparison across all experiments

## Evaluation Metrics (consistent across all experiments)

| Metric | Purpose |
|---|---|
| Exact accuracy | Correct concentration prediction |
| Within-1-class accuracy | Near-miss tolerance |
| MAE (log2 scale) | Average error magnitude |
| Confusion matrix | Failure pattern analysis |
| Per-concentration accuracy | Performance vs distance from LoD |

## Experiment Tracking

W&B dashboard logging: loss curves, accuracy, confusion matrices, per-class accuracy, LR schedule, best checkpoints. All runs comparable via config-driven YAML.
