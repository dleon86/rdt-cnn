# Phase 2: Access Bio Cross-Dataset Generalization — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Preprocess the Access Bio dataset, make the v2 framework support configurable class counts, and run a 7-experiment domain adaptation study comparing Quidel and Access Bio LFA strip images.

**Architecture:** Generalize existing v2 pipeline (preprocessing, dataset, trainer) to support multiple datasets with different class counts via YAML config. Add an evaluation script for cross-dataset testing and checkpoint-loading for fine-tuning. All experiments use ResNet-18 + CORAL ordinal.

**Tech Stack:** Python 3.8, PyTorch, torchvision, scikit-learn, OpenCV, Pillow, wandb, PyYAML

---

### Task 1: Generalize preprocessing script for any dataset

The current `preprocess_all.py` is hardcoded to `uw-quidel-covid-2021`. We need it to accept any project ID(s) and output directory.

**Files:**
- Modify: `preprocess_all.py:7-14,37-48,60`
- Test: Manual — run on 5 Access Bio images, visually inspect

**Step 1: Parameterize `preprocess_all_images` and `create_path_mapping`**

Replace the hardcoded Quidel filter with parameters:

```python
def create_path_mapping(metadata_csv='data/2022-05-uw-photos-metadata.csv',
                       output_dir='data/preprocessed_quidel_images',
                       project_ids=None,
                       image_base_dirs=None):
    """
    Create mapping between original and processed image paths.

    Args:
        project_ids: List of project_id values to filter on.
                     Default: ['uw-quidel-covid-2021']
        image_base_dirs: Dict mapping project_id -> image directory.
                         Default: {'uw-quidel-covid-2021': 'data/2022-05-uw-quidel-covid-2021'}
    """
    if project_ids is None:
        project_ids = ['uw-quidel-covid-2021']
    if image_base_dirs is None:
        image_base_dirs = {'uw-quidel-covid-2021': 'data/2022-05-uw-quidel-covid-2021'}

    df = pd.read_csv(metadata_csv)
    dfq = df[df['project_id'].isin(project_ids)].reset_index(drop=True)
    # ... rest unchanged ...
```

Apply the same parameterization to `preprocess_all_images`. The key change at line 60:

```python
# OLD:
input_path = os.path.join('data', '2022-05-uw-quidel-covid-2021', img_path)

# NEW:
project_id = row['project_id']
base_dir = image_base_dirs[project_id]
input_path = os.path.join(base_dir, img_path)
```

**Step 2: Add Access Bio entry point in `__main__`**

```python
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["quidel", "access_bio"], default="quidel")
    args = parser.parse_args()

    if args.dataset == "quidel":
        preprocess_all_images(
            project_ids=['uw-quidel-covid-2021'],
            image_base_dirs={'uw-quidel-covid-2021': 'data/2022-05-uw-quidel-covid-2021'},
            output_dir='data/preprocessed_quidel_images',
        )
    elif args.dataset == "access_bio":
        preprocess_all_images(
            project_ids=['uw-access-bio', 'uw-access-bio-2'],
            image_base_dirs={
                'uw-access-bio': 'data/2022-05-uw-access-bio',
                'uw-access-bio-2': 'data/2022-05-uw-access-bio-2',
            },
            output_dir='data/preprocessed_access_bio_images',
        )
```

**Step 3: Test on 5 Access Bio images**

```bash
# First, create output dir and test manually with a small subset
python -c "
from preprocess_all import preprocess_all_images
# Quick test on first 5 images
preprocess_all_images(
    project_ids=['uw-access-bio'],
    image_base_dirs={'uw-access-bio': 'data/2022-05-uw-access-bio'},
    output_dir='data/preprocessed_access_bio_images',
)
" 2>&1 | head -20
```

Visually inspect 5 images from `data/preprocessed_access_bio_images/`. If the tight crop fails (cartridge confuses Otsu threshold), we'll adjust. If it works, proceed.

**Step 4: Run full Access Bio preprocessing**

```bash
python preprocess_all.py --dataset access_bio
```

Expected: ~1,900 processed images in `data/preprocessed_access_bio_images/`, <5% error rate.

**Step 5: Commit**

```bash
git add preprocess_all.py
git commit -m "feat: generalize preprocessing to support Access Bio dataset"
```

---

### Task 2: Generalize `prepare_dataset.py` for Access Bio

The current script is hardcoded for Quidel filtering (project_id, problematic rdt_ids). We need a version for Access Bio.

**Files:**
- Modify: `v2/scripts/prepare_dataset.py`
- Test: Run and verify output CSV has expected row count and columns

**Step 1: Parameterize the `main()` function**

```python
def prepare_dataset(
    project_ids,
    output_csv,
    processed_images_csv,
    problematic_rdt_ids=None,
    require_positive_control=True,
):
    """Create aligned dataset CSV for any project.

    Args:
        project_ids: List of project_id values to include.
        output_csv: Path to write aligned dataset CSV.
        processed_images_csv: Path to processed_images.csv from preprocessing.
        problematic_rdt_ids: List of rdt_id strings to exclude (unless 'replace' in notes).
        require_positive_control: If True, filter to control_line == 'positive' or 'saturated'.
    """
    metadata = pd.read_csv("data/2022-05-uw-photos-metadata.csv")
    path_mapping = pd.read_csv(processed_images_csv)

    # Filter by project
    df = metadata[metadata["project_id"].isin(project_ids)].reset_index(drop=True)

    # Remove problematic rdt_ids
    if problematic_rdt_ids:
        df["rdt_id"] = df["rdt_id"].astype(str).str.strip()
        to_remove = df[
            (df["rdt_id"].isin(problematic_rdt_ids))
            & (~df["notes"].str.contains("replace", case=False, na=False))
        ]
        df = df.drop(to_remove.index).reset_index(drop=True)

    # Control line filter
    if require_positive_control:
        control_line_map = {"true": "positive", "false": "negative", "saturated": "positive"}
        df["control_line"] = df["control_line"].map(control_line_map).fillna(df["control_line"])
        df = df[df["control_line"] == "positive"].reset_index(drop=True)

    # Join with path mapping
    matched = df.merge(path_mapping, left_on="photo_uid", right_on="original_path", how="inner")

    # Concentration columns (same mapping for both datasets — same dilution protocol)
    concentration_map = {0: 0.0, 1: 10.0, 2: 5.0, 3: 2.5, 4: 1.25, 5: 0.625,
                         6: 0.3125, 7: 0.156, 8: 0.078, 9: 0.0195, 10: 0.009765625}
    epsilon = 0.001
    matched["concentration_ngml"] = matched["dilution"].map(concentration_map)
    matched["log2_concentration"] = np.log2(matched["concentration_ngml"] + epsilon)

    output = matched[["processed_path", "dilution", "concentration_ngml", "log2_concentration"]]
    output.to_csv(output_csv, index=False)
    print(f"Saved {len(output)} rows to {output_csv}")

    # Print distribution
    print("\nClass distribution:")
    for dil, count in output["dilution"].value_counts().sort_index().items():
        conc = concentration_map.get(dil, "?")
        print(f"  dilution={dil} ({conc} ng/mL): {count}")
```

**Step 2: Add CLI with dataset selector**

```python
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["quidel", "access_bio", "quidel_6class"], default="quidel")
    args = parser.parse_args()

    if args.dataset == "quidel":
        prepare_dataset(
            project_ids=["uw-quidel-covid-2021"],
            output_csv="data/preprocessed_quidel_images/aligned_dataset.csv",
            processed_images_csv="data/preprocessed_quidel_images/processed_images.csv",
            problematic_rdt_ids=["46", "47"],
        )
    elif args.dataset == "access_bio":
        prepare_dataset(
            project_ids=["uw-access-bio", "uw-access-bio-2"],
            output_csv="data/preprocessed_access_bio_images/aligned_dataset.csv",
            processed_images_csv="data/preprocessed_access_bio_images/processed_images.csv",
            problematic_rdt_ids=None,  # No known problematic IDs for Access Bio
        )
    elif args.dataset == "quidel_6class":
        # Quidel restricted to dilutions 0-5 for cross-dataset comparison
        prepare_dataset(
            project_ids=["uw-quidel-covid-2021"],
            output_csv="data/preprocessed_quidel_images/aligned_dataset_6class.csv",
            processed_images_csv="data/preprocessed_quidel_images/processed_images.csv",
            problematic_rdt_ids=["46", "47"],
        )
        # Post-filter to dilutions 0-5 only
        import pandas as pd
        path = "data/preprocessed_quidel_images/aligned_dataset_6class.csv"
        df = pd.read_csv(path)
        df = df[df["dilution"] <= 5]
        df.to_csv(path, index=False)
        print(f"\nFiltered to 6-class (dilutions 0-5): {len(df)} rows")
```

**Step 3: Run for Access Bio and Quidel-6class**

```bash
python -m v2.scripts.prepare_dataset --dataset access_bio
python -m v2.scripts.prepare_dataset --dataset quidel_6class
```

Expected:
- Access Bio: ~1,660 rows (dilutions 0-5)
- Quidel 6-class: ~882 rows (dilutions 0-5 only, from the original 1,940)

**Step 4: Commit**

```bash
git add v2/scripts/prepare_dataset.py
git commit -m "feat: generalize prepare_dataset for Access Bio and 6-class Quidel"
```

---

### Task 3: Make num_classes configurable in the model pipeline

Currently `NUM_DILUTION_CLASSES = 12` is hardcoded in `datasets.py:90` and `trainer.py:99,103`. For 6-class experiments, we need this configurable via YAML.

**Files:**
- Modify: `v2/data/datasets.py:88-94`
- Modify: `v2/training/trainer.py:96-105`
- Modify: `v2/data/constants.py`
- Test: `v2/tests/test_datasets.py`, `v2/tests/test_trainer.py`

**Step 1: Add `num_classes` to config and dataset**

In `v2/data/constants.py`, add:
```python
# 6-class subset (for cross-dataset comparison with Access Bio)
CONCENTRATION_MAP_6CLASS = {k: v for k, v in CONCENTRATION_MAP.items() if k <= 5}
NUM_DILUTION_CLASSES_6 = 6
```

In `v2/data/datasets.py`, change `__init__` to accept `num_classes`:

```python
def __init__(
    self,
    dataset_csv: str,
    label_mode: str = "classification",
    transform=None,
    image_size=(224, 896),
    num_classes=None,
):
    # ... existing code ...
    # Determine num_classes from data if not specified
    if num_classes is not None:
        self.num_classes = num_classes
    else:
        self.num_classes = max(self.labels) + 1
```

In `__getitem__`, replace `NUM_DILUTION_CLASSES` with `self.num_classes`:

```python
elif self.label_mode == "ordinal":
    K = self.num_classes
    label = torch.zeros(K - 1, dtype=torch.float32)
    for k in range(K - 1):
        if dilution_idx > k:
            label[k] = 1.0
```

**Step 2: Make trainer read `num_classes` from config**

In `v2/training/trainer.py`, modify `_build_head` (line 96-105):

```python
def _build_head(self, in_features: int, config: dict) -> nn.Module:
    dropout = config['model'].get('dropout', 0.3)
    num_classes = config['model'].get('num_classes', 12)
    if self.label_mode == 'classification':
        return ClassificationHead(in_features, num_classes, dropout=dropout)
    elif self.label_mode == 'regression':
        return RegressionHead(in_features, dropout=dropout)
    elif self.label_mode == 'ordinal':
        return OrdinalHead(in_features, num_classes, dropout=dropout)
    else:
        raise ValueError(f"Unknown label_mode: {self.label_mode}")
```

Also update `get_class_weights` and `get_sample_weights` in `datasets.py` to use `self.num_classes` instead of `NUM_ALL_CLASSES`.

**Step 3: Pass `num_classes` in `train.py`**

In `v2/scripts/train.py`, when creating datasets:

```python
num_classes = config.get('model', {}).get('num_classes', 12)

train_dataset = RDTDataset(
    dataset_csv=dataset_csv,
    label_mode=label_mode,
    transform=train_transform,
    image_size=image_size,
    num_classes=num_classes,
)
# Same for val_dataset
```

**Step 4: Run existing tests**

```bash
python -m pytest v2/tests/ -v
```

All existing tests should pass (they use default `num_classes=12`).

**Step 5: Commit**

```bash
git add v2/data/constants.py v2/data/datasets.py v2/training/trainer.py v2/scripts/train.py
git commit -m "feat: make num_classes configurable for cross-dataset experiments"
```

---

### Task 4: Add cross-dataset evaluation script

We need a script that loads a trained checkpoint and evaluates it on a *different* dataset's CSV. This is critical for zero-shot transfer experiments.

**Files:**
- Create: `v2/scripts/evaluate.py`
- Test: Manual — evaluate a saved Quidel checkpoint on Access Bio data

**Step 1: Write the evaluation script**

```python
"""Evaluate a trained checkpoint on a dataset.

Usage:
    python -m v2.scripts.evaluate \
        --checkpoint v2/results/experiment_best.pth \
        --dataset data/preprocessed_access_bio_images/aligned_dataset.csv \
        --device cuda
"""

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from v2.data.datasets import RDTDataset
from v2.models.backbones import get_backbone
from v2.models.heads import ClassificationHead, RegressionHead, OrdinalHead
from v2.training.trainer import RDTModel
from v2.training.metrics import MetricTracker
from v2.utils.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate checkpoint on a dataset")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to aligned_dataset.csv to evaluate on")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    # Load checkpoint (contains config)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']
    label_mode = config['model']['label_mode']
    num_classes = config['model'].get('num_classes', 12)
    image_size = tuple(config['data'].get('image_size', [224, 896]))

    # Rebuild model
    model_cfg = config['model']
    backbone = get_backbone(
        model_cfg['backbone'],
        image_size=image_size,
        pretrained=False,  # We're loading weights anyway
    )

    if label_mode == 'classification':
        head = ClassificationHead(backbone.out_features, num_classes, dropout=0.0)
    elif label_mode == 'regression':
        head = RegressionHead(backbone.out_features, dropout=0.0)
    elif label_mode == 'ordinal':
        head = OrdinalHead(backbone.out_features, num_classes, dropout=0.0)

    model = RDTModel(backbone, head).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load evaluation dataset
    dataset = RDTDataset(
        dataset_csv=args.dataset,
        label_mode=label_mode,
        transform=None,
        image_size=image_size,
        num_classes=num_classes,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Evaluate
    metric_tracker = MetricTracker(label_mode)
    total_loss = 0.0
    num_batches = 0

    from v2.training.losses import get_loss_fn
    criterion = get_loss_fn(label_mode)

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            num_batches += 1

            if label_mode == 'ordinal':
                metric_tracker.update(outputs.cpu().tolist(), targets.cpu().tolist(), is_logits=True)
            elif label_mode == 'classification':
                preds = outputs.argmax(dim=1).cpu().tolist()
                metric_tracker.update(preds, targets.cpu().tolist())
            else:
                metric_tracker.update(outputs.cpu().tolist(), targets.cpu().tolist())

    avg_loss = total_loss / max(num_batches, 1)
    metrics = metric_tracker.compute()

    print(f"\nEvaluation Results")
    print(f"{'='*40}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset: {args.dataset}")
    print(f"Samples: {len(dataset)}")
    print(f"Loss: {avg_loss:.4f}")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
```

**Step 2: Test with existing Quidel checkpoint (if available)**

```bash
python -m v2.scripts.evaluate \
    --checkpoint v2/results/resnet18_ordinal_quick_fold1_best.pth \
    --dataset data/preprocessed_quidel_images/aligned_dataset.csv
```

**Step 3: Commit**

```bash
git add v2/scripts/evaluate.py
git commit -m "feat: add cross-dataset evaluation script"
```

---

### Task 5: Add checkpoint loading for fine-tuning

The trainer already has `load_checkpoint()`, but `train.py` doesn't use it. Add a `--checkpoint` CLI arg and `model.checkpoint` config key.

**Files:**
- Modify: `v2/scripts/train.py:32-39,180`
- Test: Manual — verify training resumes from checkpoint

**Step 1: Add CLI arg**

In `parse_args()`:
```python
parser.add_argument("--checkpoint", type=str, default=None,
                    help="Path to checkpoint for fine-tuning (loads model weights only)")
```

**Step 2: Load checkpoint after Trainer creation**

In `main()`, after the Trainer is created (line 180), before `trainer.train()`:

```python
# ---- Create trainer and run ----
trainer = Trainer(config, device=device)

# Load checkpoint for fine-tuning (model weights only, fresh optimizer)
checkpoint_path = args.checkpoint or config.get('model', {}).get('checkpoint')
if checkpoint_path:
    print(f"Loading checkpoint for fine-tuning: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    trainer.model.load_state_dict(ckpt['model_state_dict'])
    # Note: optimizer is NOT loaded — fresh optimizer for fine-tuning

history = trainer.train(train_loader, val_loader)
```

**Step 3: Commit**

```bash
git add v2/scripts/train.py
git commit -m "feat: add checkpoint loading for fine-tuning in train.py"
```

---

### Task 6: Add combined dataset support

For experiments 6 and 7, we need to train on Quidel-6class + Access Bio combined. Simplest approach: concatenate CSVs.

**Files:**
- Create: `v2/scripts/combine_datasets.py`

**Step 1: Write the combination script**

```python
"""Combine multiple aligned dataset CSVs into one.

Usage:
    python -m v2.scripts.combine_datasets \
        data/preprocessed_quidel_images/aligned_dataset_6class.csv \
        data/preprocessed_access_bio_images/aligned_dataset.csv \
        --output data/combined_6class/aligned_dataset.csv
"""

import argparse
import os
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csvs", nargs="+", help="Input CSV files to combine")
    parser.add_argument("--output", required=True, help="Output combined CSV path")
    args = parser.parse_args()

    dfs = []
    for csv_path in args.csvs:
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} rows from {csv_path}")
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    combined.to_csv(args.output, index=False)
    print(f"\nCombined: {len(combined)} rows -> {args.output}")
    print("\nClass distribution:")
    for dil, count in combined["dilution"].value_counts().sort_index().items():
        print(f"  dilution={dil}: {count}")


if __name__ == "__main__":
    main()
```

**Step 2: Run it**

```bash
python -m v2.scripts.combine_datasets \
    data/preprocessed_quidel_images/aligned_dataset_6class.csv \
    data/preprocessed_access_bio_images/aligned_dataset.csv \
    --output data/combined_6class/aligned_dataset.csv
```

**Step 3: Commit**

```bash
git add v2/scripts/combine_datasets.py
git commit -m "feat: add script to combine dataset CSVs for joint training"
```

---

### Task 7: Create YAML configs for all 7 experiments

One config per experiment, all extending `base.yaml`.

**Files:**
- Create: `v2/configs/phase2/quidel_6class_ordinal.yaml`
- Create: `v2/configs/phase2/access_bio_ordinal.yaml`
- Create: `v2/configs/phase2/zeroshot_quidel_to_access.yaml` (not a training config — used with evaluate.py)
- Create: `v2/configs/phase2/zeroshot_access_to_quidel.yaml` (not a training config)
- Create: `v2/configs/phase2/finetune_quidel_to_access.yaml`
- Create: `v2/configs/phase2/combined_ordinal.yaml`
- Create: `v2/configs/phase2/finetune_combined_to_access.yaml`

**Step 1: Create the configs**

`v2/configs/phase2/quidel_6class_ordinal.yaml` (Experiment 1):
```yaml
_base_: "../base.yaml"

experiment:
  name: "phase2_quidel_6class"
  description: "Quidel 6-class ordinal baseline (dilutions 0-5)"

model:
  backbone: "resnet18"
  pretrained: true
  label_mode: "ordinal"
  num_classes: 6
  dropout: 0.3
  freeze_epochs: 5

training:
  num_epochs: 50
  batch_size: 16
  k_folds: 1
  early_stopping_patience: 10

data:
  dataset_csv: "data/preprocessed_quidel_images/aligned_dataset_6class.csv"
  num_workers: 0

optimizer:
  lr: 0.0001
  lr_backbone: 0.00001

wandb:
  enabled: true
  project: "rdt-cnn-v2"
```

`v2/configs/phase2/access_bio_ordinal.yaml` (Experiment 2):
```yaml
_base_: "../base.yaml"

experiment:
  name: "phase2_access_bio"
  description: "Access Bio 6-class ordinal baseline"

model:
  backbone: "resnet18"
  pretrained: true
  label_mode: "ordinal"
  num_classes: 6
  dropout: 0.3
  freeze_epochs: 5

training:
  num_epochs: 50
  batch_size: 16
  k_folds: 1
  early_stopping_patience: 10

data:
  dataset_csv: "data/preprocessed_access_bio_images/aligned_dataset.csv"
  num_workers: 0

optimizer:
  lr: 0.0001
  lr_backbone: 0.00001

wandb:
  enabled: true
  project: "rdt-cnn-v2"
```

`v2/configs/phase2/finetune_quidel_to_access.yaml` (Experiment 5):
```yaml
_base_: "../base.yaml"

experiment:
  name: "phase2_finetune_q2a"
  description: "Fine-tune Quidel-6class model on Access Bio"

model:
  backbone: "resnet18"
  pretrained: true
  label_mode: "ordinal"
  num_classes: 6
  dropout: 0.3
  freeze_epochs: 0
  checkpoint: "v2/results/phase2_quidel_6class_fold1_best.pth"

training:
  num_epochs: 30
  batch_size: 16
  k_folds: 1
  early_stopping_patience: 10

data:
  dataset_csv: "data/preprocessed_access_bio_images/aligned_dataset.csv"
  num_workers: 0

optimizer:
  lr: 0.00005
  lr_backbone: 0.000005

wandb:
  enabled: true
  project: "rdt-cnn-v2"
```

`v2/configs/phase2/combined_ordinal.yaml` (Experiment 6):
```yaml
_base_: "../base.yaml"

experiment:
  name: "phase2_combined"
  description: "Combined Quidel-6class + Access Bio ordinal"

model:
  backbone: "resnet18"
  pretrained: true
  label_mode: "ordinal"
  num_classes: 6
  dropout: 0.3
  freeze_epochs: 5

training:
  num_epochs: 50
  batch_size: 16
  k_folds: 1
  early_stopping_patience: 10

data:
  dataset_csv: "data/combined_6class/aligned_dataset.csv"
  num_workers: 0

optimizer:
  lr: 0.0001
  lr_backbone: 0.00001

wandb:
  enabled: true
  project: "rdt-cnn-v2"
```

`v2/configs/phase2/finetune_combined_to_access.yaml` (Experiment 7):
```yaml
_base_: "../base.yaml"

experiment:
  name: "phase2_finetune_c2a"
  description: "Fine-tune combined model on Access Bio"

model:
  backbone: "resnet18"
  pretrained: true
  label_mode: "ordinal"
  num_classes: 6
  dropout: 0.3
  freeze_epochs: 0
  checkpoint: "v2/results/phase2_combined_fold1_best.pth"

training:
  num_epochs: 30
  batch_size: 16
  k_folds: 1
  early_stopping_patience: 10

data:
  dataset_csv: "data/preprocessed_access_bio_images/aligned_dataset.csv"
  num_workers: 0

optimizer:
  lr: 0.00005
  lr_backbone: 0.000005

wandb:
  enabled: true
  project: "rdt-cnn-v2"
```

**Step 2: Commit**

```bash
git add v2/configs/phase2/
git commit -m "feat: add Phase 2 experiment configs (7 experiments)"
```

---

### Task 8: Run preprocessing and data preparation

This is the execution task — actually preprocess Access Bio images and create all CSVs.

**Step 1: Test preprocessing on Access Bio**

```bash
python preprocess_all.py --dataset access_bio
```

Visually inspect ~20 random images from `data/preprocessed_access_bio_images/`. Check error rate.

**Step 2: Create aligned CSVs**

```bash
python -m v2.scripts.prepare_dataset --dataset access_bio
python -m v2.scripts.prepare_dataset --dataset quidel_6class
```

**Step 3: Create combined CSV**

```bash
python -m v2.scripts.combine_datasets \
    data/preprocessed_quidel_images/aligned_dataset_6class.csv \
    data/preprocessed_access_bio_images/aligned_dataset.csv \
    --output data/combined_6class/aligned_dataset.csv
```

**Step 4: Verify row counts**

```bash
python -c "
import pandas as pd
for name, path in [
    ('Quidel 6-class', 'data/preprocessed_quidel_images/aligned_dataset_6class.csv'),
    ('Access Bio', 'data/preprocessed_access_bio_images/aligned_dataset.csv'),
    ('Combined', 'data/combined_6class/aligned_dataset.csv'),
]:
    df = pd.read_csv(path)
    print(f'{name}: {len(df)} rows, dilutions: {sorted(df.dilution.unique())}')
"
```

Expected:
- Quidel 6-class: ~882 rows, dilutions [0,1,2,3,4,5]
- Access Bio: ~1,660 rows, dilutions [0,1,2,3,4,5]
- Combined: ~2,542 rows, dilutions [0,1,2,3,4,5]

---

### Task 9: Run experiments 1-2 (baselines)

**Step 1: Experiment 1 — Quidel 6-class baseline**

```bash
python -m v2.scripts.train --config v2/configs/phase2/quidel_6class_ordinal.yaml
```

Record: exact_accuracy, within_1_accuracy, rank_mae

**Step 2: Experiment 2 — Access Bio baseline**

```bash
python -m v2.scripts.train --config v2/configs/phase2/access_bio_ordinal.yaml
```

Record same metrics. Compare to Quidel baseline.

---

### Task 10: Run experiments 3-4 (zero-shot transfer)

**Step 1: Experiment 3 — Quidel → Access Bio (zero-shot)**

```bash
python -m v2.scripts.evaluate \
    --checkpoint v2/results/phase2_quidel_6class_fold1_best.pth \
    --dataset data/preprocessed_access_bio_images/aligned_dataset.csv
```

**Step 2: Experiment 4 — Access Bio → Quidel (zero-shot)**

```bash
python -m v2.scripts.evaluate \
    --checkpoint v2/results/phase2_access_bio_fold1_best.pth \
    --dataset data/preprocessed_quidel_images/aligned_dataset_6class.csv
```

---

### Task 11: Run experiments 5-7 (fine-tuning and combined)

**Step 1: Experiment 5 — Fine-tune Quidel model on Access Bio**

```bash
python -m v2.scripts.train \
    --config v2/configs/phase2/finetune_quidel_to_access.yaml \
    --checkpoint v2/results/phase2_quidel_6class_fold1_best.pth
```

**Step 2: Experiment 6 — Combined training**

```bash
python -m v2.scripts.train --config v2/configs/phase2/combined_ordinal.yaml
```

**Step 3: Experiment 7 — Fine-tune combined on Access Bio**

```bash
python -m v2.scripts.train \
    --config v2/configs/phase2/finetune_combined_to_access.yaml \
    --checkpoint v2/results/phase2_combined_fold1_best.pth
```

**Step 4: Evaluate combined model on both datasets separately**

```bash
python -m v2.scripts.evaluate \
    --checkpoint v2/results/phase2_combined_fold1_best.pth \
    --dataset data/preprocessed_access_bio_images/aligned_dataset.csv

python -m v2.scripts.evaluate \
    --checkpoint v2/results/phase2_combined_fold1_best.pth \
    --dataset data/preprocessed_quidel_images/aligned_dataset_6class.csv
```

**Step 5: Commit results summary**

After all experiments, compile a results table and commit.

```bash
git add -A
git commit -m "feat: Phase 2 complete — cross-dataset generalization experiments"
```
