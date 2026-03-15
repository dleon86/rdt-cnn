# RDT-CNN v2 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a clean, config-driven ML training framework in `v2/` that trains CNet, ResNet-18, and ordinal regression models on preprocessed Quidel LFA images.

**Architecture:** Modular backbone + head design with YAML configs. Each experiment is a config file specifying architecture, loss strategy, and hyperparameters. W&B tracks all runs for comparison.

**Tech Stack:** PyTorch, torchvision (pretrained models), wandb, PyYAML, scikit-learn, PIL/OpenCV

---

## Phase 1: Foundation (Tasks 1-6)

### Task 1: Project Scaffolding

**Files:**
- Create: `v2/__init__.py`
- Create: `v2/data/__init__.py`
- Create: `v2/models/__init__.py`
- Create: `v2/training/__init__.py`
- Create: `v2/scripts/__init__.py`
- Create: `v2/utils/__init__.py`
- Create: `v2/configs/`
- Create: `v2/results/`
- Create: `requirements.txt` (update existing)

**Step 1: Create directory structure**

```bash
mkdir -p v2/{configs,data,models,training,scripts,utils,results,tests}
touch v2/__init__.py v2/data/__init__.py v2/models/__init__.py
touch v2/training/__init__.py v2/scripts/__init__.py v2/utils/__init__.py
```

**Step 2: Update requirements.txt**

```
torch>=2.0.0
torchvision>=0.15.0
wandb>=0.15.0
pyyaml>=6.0
scikit-learn>=1.0
Pillow>=9.0
opencv-python>=4.5
numpy>=1.21
pandas>=1.3
tqdm>=4.60
matplotlib>=3.5
```

**Step 3: Commit**

```bash
git add v2/ requirements.txt
git commit -m "feat: scaffold v2 project structure"
```

---

### Task 2: Dataset Module

**Files:**
- Create: `v2/data/datasets.py`
- Create: `v2/data/constants.py`
- Create: `v2/tests/test_datasets.py`

**Step 1: Write constants**

`v2/data/constants.py`:
```python
"""Dataset constants for Quidel LFA strip images."""

# Dilution index -> concentration in ng/mL
CONCENTRATION_MAP = {
    0: 0.0,          # negative control
    1: 10.0,
    2: 5.0,
    3: 2.5,
    4: 1.25,
    5: 0.625,
    6: 0.3125,
    7: 0.156,
    8: 0.078,
    9: 0.0195,
    10: 0.009765625,
}

# Class names for display/confusion matrices
CLASS_NAMES = [
    'negative',
    '10.00 ng/mL',
    '5.00 ng/mL',
    '2.50 ng/mL',
    '1.25 ng/mL',
    '0.625 ng/mL',
    '0.3125 ng/mL',
    '0.1563 ng/mL',
    '0.0781 ng/mL',
    '0.0391 ng/mL',
    '0.0195 ng/mL',
    '0.009765625 ng/mL',
    'invalid',
]

NUM_DILUTION_CLASSES = 12  # 0-11 (excluding invalid for ordinal)
NUM_ALL_CLASSES = 13       # 0-12 (including invalid)

import numpy as np

def dilution_to_log2(dilution_idx):
    """Convert dilution index to log2(concentration + epsilon)."""
    conc = CONCENTRATION_MAP.get(dilution_idx, 0.0)
    return np.log2(conc + 0.001)
```

**Step 2: Write the dataset class**

`v2/data/datasets.py`:
```python
"""Dataset classes for RDT LFA strip images."""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from v2.data.constants import CONCENTRATION_MAP, dilution_to_log2, NUM_DILUTION_CLASSES


class RDTDataset(Dataset):
    """
    Dataset for preprocessed RDT lateral flow assay images.

    Supports three label modes:
    - 'classification': integer class labels (0-12)
    - 'regression': log2-transformed continuous concentration
    - 'ordinal': K-1 binary labels for CORAL ordinal regression
    """

    def __init__(self, labels_csv, images_csv, label_mode='classification',
                 transform=None, image_size=(224, 896)):
        """
        Args:
            labels_csv: Path to CSV with dilution class indices (no header, single column)
            images_csv: Path to CSV mapping original_path -> processed_path
            label_mode: One of 'classification', 'regression', 'ordinal'
            transform: Optional torchvision transform (applied after resize)
            image_size: (height, width) to resize images to
        """
        self.label_mode = label_mode
        self.image_size = image_size
        self.transform = transform

        # Load labels
        self.labels_df = pd.read_csv(labels_csv, header=None)
        self.dilution_indices = self.labels_df.iloc[:, 0].values.astype(int)

        # Load image paths
        self.paths_df = pd.read_csv(images_csv)
        if 'processed_path' in self.paths_df.columns:
            self.image_paths = self.paths_df['processed_path'].values
        else:
            self.image_paths = self.paths_df.iloc[:, 0].values

        assert len(self.dilution_indices) == len(self.image_paths), \
            f"Label count ({len(self.dilution_indices)}) != image count ({len(self.image_paths)})"

        # Base resize + to tensor
        self.base_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),  # scales to [0, 1]
        ])

        # For weighted sampling in classification mode
        self.targets = self.dilution_indices.tolist()

    def __len__(self):
        return len(self.dilution_indices)

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        # Resize and convert to tensor
        image = self.base_transform(image)

        # Apply additional augmentation transforms if provided
        if self.transform is not None:
            image = self.transform(image)

        # Create label based on mode
        dilution_idx = int(self.dilution_indices[idx])

        if self.label_mode == 'classification':
            label = torch.tensor(dilution_idx, dtype=torch.long)

        elif self.label_mode == 'regression':
            log_conc = dilution_to_log2(dilution_idx)
            label = torch.tensor(log_conc, dtype=torch.float32)

        elif self.label_mode == 'ordinal':
            # K-1 binary labels: label[k] = 1 if class > k
            # For K=12 classes (0-11), we have 11 binary thresholds
            num_thresholds = NUM_DILUTION_CLASSES - 1
            ordinal_label = torch.zeros(num_thresholds, dtype=torch.float32)
            # Note: higher dilution_idx = lower concentration = harder to detect
            # So ordinal encodes: is this concentration >= level k?
            # dilution_idx 0 = negative (lowest), dilution_idx 1 = 10 ng/mL (highest)
            # We want: label[k] = 1 if the sample has concentration > threshold k
            for k in range(num_thresholds):
                ordinal_label[k] = 1.0 if dilution_idx > k else 0.0
            label = ordinal_label

        else:
            raise ValueError(f"Unknown label_mode: {self.label_mode}")

        return image, label

    def get_class_weights(self):
        """Compute inverse-frequency class weights for CrossEntropyLoss."""
        counts = np.bincount(self.dilution_indices, minlength=NUM_DILUTION_CLASSES)
        # Avoid division by zero for missing classes
        counts = np.maximum(counts, 1)
        weights = 1.0 / counts.astype(np.float32)
        weights /= weights.sum()  # normalize
        return torch.tensor(weights, dtype=torch.float32)

    def get_sample_weights(self):
        """Compute per-sample weights for WeightedRandomSampler."""
        counts = np.bincount(self.dilution_indices, minlength=NUM_DILUTION_CLASSES)
        counts = np.maximum(counts, 1)
        class_weights = 1.0 / counts.astype(np.float32)
        sample_weights = class_weights[self.dilution_indices]
        return torch.tensor(sample_weights, dtype=torch.float64)
```

**Step 3: Write the test**

`v2/tests/test_datasets.py`:
```python
"""Tests for dataset loading and label modes."""

import pytest
import torch
from pathlib import Path
from v2.data.datasets import RDTDataset
from v2.data.constants import NUM_DILUTION_CLASSES

# Paths relative to project root
LABELS_CSV = 'data/preprocessed_quidel_images/dfq_labels.csv'
IMAGES_CSV = 'data/preprocessed_quidel_images/processed_images.csv'


@pytest.fixture
def dataset_cls():
    return RDTDataset(LABELS_CSV, IMAGES_CSV, label_mode='classification')


@pytest.fixture
def dataset_reg():
    return RDTDataset(LABELS_CSV, IMAGES_CSV, label_mode='regression')


@pytest.fixture
def dataset_ord():
    return RDTDataset(LABELS_CSV, IMAGES_CSV, label_mode='ordinal')


def test_dataset_length(dataset_cls):
    assert len(dataset_cls) > 1000, "Expected at least 1000 samples"


def test_classification_label_shape(dataset_cls):
    image, label = dataset_cls[0]
    assert image.shape == (3, 224, 896), f"Unexpected image shape: {image.shape}"
    assert label.dtype == torch.long
    assert 0 <= label.item() <= 12


def test_regression_label_shape(dataset_reg):
    image, label = dataset_reg[0]
    assert label.dtype == torch.float32
    assert -15 < label.item() < 10, f"log2 concentration out of range: {label.item()}"


def test_ordinal_label_shape(dataset_ord):
    image, label = dataset_ord[0]
    assert label.shape == (NUM_DILUTION_CLASSES - 1,)
    assert label.dtype == torch.float32
    assert all(v in (0.0, 1.0) for v in label)


def test_ordinal_label_monotonic(dataset_ord):
    """Ordinal labels should be monotonically non-increasing (1,1,1,0,0,0)."""
    _, label = dataset_ord[0]
    for i in range(len(label) - 1):
        if label[i] == 0.0:
            assert label[i + 1] == 0.0, "Ordinal label not monotonic"


def test_class_weights(dataset_cls):
    weights = dataset_cls.get_class_weights()
    assert weights.shape == (NUM_DILUTION_CLASSES,)
    assert torch.all(weights > 0)


def test_sample_weights(dataset_cls):
    weights = dataset_cls.get_sample_weights()
    assert len(weights) == len(dataset_cls)
    assert torch.all(weights > 0)
```

**Step 4: Run tests**

```bash
cd C:/Users/danny/Documents/School/Spr2022/Project563
python -m pytest v2/tests/test_datasets.py -v
```

Expected: All tests pass.

**Step 5: Commit**

```bash
git add v2/data/ v2/tests/
git commit -m "feat: add dataset module with classification, regression, and ordinal label modes"
```

---

### Task 3: Loss Functions Module

**Files:**
- Create: `v2/training/losses.py`
- Create: `v2/tests/test_losses.py`

**Step 1: Write the test**

`v2/tests/test_losses.py`:
```python
"""Tests for loss functions."""

import pytest
import torch
from v2.training.losses import get_loss_fn


def test_classification_loss():
    loss_fn = get_loss_fn('classification', num_classes=12)
    logits = torch.randn(4, 12)
    targets = torch.tensor([0, 3, 5, 11], dtype=torch.long)
    loss = loss_fn(logits, targets)
    assert loss.shape == ()
    assert loss.item() > 0


def test_regression_loss():
    loss_fn = get_loss_fn('regression')
    preds = torch.tensor([1.0, 2.0, 3.0, -5.0])
    targets = torch.tensor([1.1, 2.2, 2.8, -4.5])
    loss = loss_fn(preds, targets)
    assert loss.shape == ()
    assert loss.item() > 0


def test_ordinal_loss():
    loss_fn = get_loss_fn('ordinal', num_classes=12)
    # Model outputs K-1 = 11 logits
    logits = torch.randn(4, 11)
    # Ordinal targets: binary vectors of length 11
    targets = torch.tensor([
        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # class 3
        [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],  # class 5
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # class 0
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # class 11
    ], dtype=torch.float32)
    loss = loss_fn(logits, targets)
    assert loss.shape == ()
    assert loss.item() > 0


def test_classification_with_weights():
    weights = torch.ones(12) / 12
    weights[0] = 0.5  # upweight class 0
    loss_fn = get_loss_fn('classification', num_classes=12, class_weights=weights)
    logits = torch.randn(4, 12)
    targets = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    loss = loss_fn(logits, targets)
    assert loss.item() > 0
```

**Step 2: Run tests to verify they fail**

```bash
python -m pytest v2/tests/test_losses.py -v
```

Expected: FAIL (module not found)

**Step 3: Implement losses**

`v2/training/losses.py`:
```python
"""Loss functions for classification, regression, and ordinal regression."""

import torch
import torch.nn as nn


class CoralOrdinalLoss(nn.Module):
    """
    CORAL (Consistent Rank Logits) ordinal regression loss.

    For K classes, the model outputs K-1 logits. Each logit k represents
    P(class > k). The loss is the sum of K-1 binary cross-entropy losses.
    """

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        """
        Args:
            logits: (batch, K-1) raw logits
            targets: (batch, K-1) binary ordinal labels
        """
        return self.bce(logits, targets)


def get_loss_fn(label_mode, num_classes=12, class_weights=None):
    """
    Factory function for loss functions.

    Args:
        label_mode: 'classification', 'regression', or 'ordinal'
        num_classes: number of classes (for classification/ordinal)
        class_weights: optional tensor of class weights (for classification)

    Returns:
        nn.Module loss function
    """
    if label_mode == 'classification':
        return nn.CrossEntropyLoss(weight=class_weights)

    elif label_mode == 'regression':
        return nn.HuberLoss(delta=1.0)

    elif label_mode == 'ordinal':
        return CoralOrdinalLoss()

    else:
        raise ValueError(f"Unknown label_mode: {label_mode}")
```

**Step 4: Run tests to verify they pass**

```bash
python -m pytest v2/tests/test_losses.py -v
```

Expected: All pass.

**Step 5: Commit**

```bash
git add v2/training/losses.py v2/tests/test_losses.py
git commit -m "feat: add loss functions — CrossEntropy, Huber, CORAL ordinal"
```

---

### Task 4: Metrics Module

**Files:**
- Create: `v2/training/metrics.py`
- Create: `v2/tests/test_metrics.py`

**Step 1: Write the test**

`v2/tests/test_metrics.py`:
```python
"""Tests for evaluation metrics."""

import pytest
import torch
from v2.training.metrics import MetricTracker


def test_classification_metrics():
    tracker = MetricTracker('classification')
    preds = torch.tensor([0, 1, 2, 3, 4])
    targets = torch.tensor([0, 1, 3, 3, 5])  # 3/5 exact, 4/5 within-1
    tracker.update(preds, targets)
    results = tracker.compute()
    assert results['exact_accuracy'] == pytest.approx(60.0)
    assert results['within_1_accuracy'] == pytest.approx(80.0)


def test_regression_metrics():
    tracker = MetricTracker('regression')
    preds = torch.tensor([1.0, 2.0, 3.0])
    targets = torch.tensor([1.0, 2.5, 3.0])
    tracker.update(preds, targets)
    results = tracker.compute()
    assert 'mae' in results
    assert 'rmse' in results
    assert results['mae'] == pytest.approx(0.1667, abs=0.01)


def test_ordinal_metrics():
    tracker = MetricTracker('ordinal', num_classes=5)
    # Logits: 4 thresholds. Positive logit = predict class > k.
    logits = torch.tensor([
        [5.0, 5.0, -5.0, -5.0],  # predicted class 2
        [5.0, 5.0, 5.0, -5.0],   # predicted class 3
    ])
    # Ordinal targets
    targets = torch.tensor([
        [1, 1, 0, 0],  # true class 2
        [1, 1, 1, 1],  # true class 4
    ])
    tracker.update(logits, targets, is_logits=True)
    results = tracker.compute()
    assert results['exact_accuracy'] == pytest.approx(50.0)


def test_tracker_reset():
    tracker = MetricTracker('classification')
    preds = torch.tensor([0, 1])
    targets = torch.tensor([0, 1])
    tracker.update(preds, targets)
    tracker.reset()
    results = tracker.compute()
    assert results['exact_accuracy'] == 0.0
```

**Step 2: Run tests to verify they fail**

```bash
python -m pytest v2/tests/test_metrics.py -v
```

**Step 3: Implement metrics**

`v2/training/metrics.py`:
```python
"""Evaluation metrics for all label modes."""

import torch
import numpy as np


class MetricTracker:
    """
    Tracks and computes metrics for classification, regression, and ordinal modes.

    Call update() with each batch, then compute() to get final metrics.
    """

    def __init__(self, label_mode, num_classes=12, regression_threshold=0.2):
        self.label_mode = label_mode
        self.num_classes = num_classes
        self.regression_threshold = regression_threshold
        self.reset()

    def reset(self):
        self.all_preds = []
        self.all_targets = []

    def update(self, preds, targets, is_logits=False):
        """
        Add a batch of predictions and targets.

        Args:
            preds: model output (logits for classification/ordinal, values for regression)
            targets: ground truth labels
            is_logits: if True, preds are raw logits (used for ordinal)
        """
        if self.label_mode == 'classification':
            if preds.dim() > 1:
                preds = preds.argmax(dim=1)
            self.all_preds.append(preds.detach().cpu())
            self.all_targets.append(targets.detach().cpu())

        elif self.label_mode == 'regression':
            self.all_preds.append(preds.detach().cpu().float())
            self.all_targets.append(targets.detach().cpu().float())

        elif self.label_mode == 'ordinal':
            if is_logits:
                # Convert logits to predicted class: count how many thresholds are exceeded
                predicted_classes = (preds > 0).sum(dim=1).detach().cpu()
                true_classes = targets.sum(dim=1).detach().cpu()
            else:
                predicted_classes = preds.detach().cpu()
                true_classes = targets.detach().cpu()
            self.all_preds.append(predicted_classes)
            self.all_targets.append(true_classes)

    def compute(self):
        """Compute all metrics for the accumulated predictions."""
        if len(self.all_preds) == 0:
            return self._empty_results()

        preds = torch.cat(self.all_preds)
        targets = torch.cat(self.all_targets)

        if self.label_mode == 'classification':
            return self._classification_metrics(preds, targets)
        elif self.label_mode == 'regression':
            return self._regression_metrics(preds, targets)
        elif self.label_mode == 'ordinal':
            return self._ordinal_metrics(preds, targets)

    def _classification_metrics(self, preds, targets):
        exact = (preds == targets).float().mean().item() * 100
        within_1 = (torch.abs(preds - targets) <= 1).float().mean().item() * 100
        return {
            'exact_accuracy': exact,
            'within_1_accuracy': within_1,
        }

    def _regression_metrics(self, preds, targets):
        errors = preds - targets
        mae = torch.abs(errors).mean().item()
        rmse = torch.sqrt((errors ** 2).mean()).item()
        # Percentage within threshold relative error
        relative_error = torch.abs(errors) / (torch.abs(targets) + 1e-8)
        within_threshold = (relative_error <= self.regression_threshold).float().mean().item() * 100
        return {
            'mae': mae,
            'rmse': rmse,
            f'within_{int(self.regression_threshold*100)}pct': within_threshold,
            'exact_accuracy': within_threshold,  # primary metric for comparison
        }

    def _ordinal_metrics(self, preds, targets):
        exact = (preds == targets).float().mean().item() * 100
        within_1 = (torch.abs(preds.float() - targets.float()) <= 1).float().mean().item() * 100
        mae = torch.abs(preds.float() - targets.float()).mean().item()
        return {
            'exact_accuracy': exact,
            'within_1_accuracy': within_1,
            'rank_mae': mae,
        }

    def _empty_results(self):
        if self.label_mode == 'classification':
            return {'exact_accuracy': 0.0, 'within_1_accuracy': 0.0}
        elif self.label_mode == 'regression':
            return {'mae': 0.0, 'rmse': 0.0, f'within_{int(self.regression_threshold*100)}pct': 0.0, 'exact_accuracy': 0.0}
        elif self.label_mode == 'ordinal':
            return {'exact_accuracy': 0.0, 'within_1_accuracy': 0.0, 'rank_mae': 0.0}
```

**Step 4: Run tests**

```bash
python -m pytest v2/tests/test_metrics.py -v
```

Expected: All pass.

**Step 5: Commit**

```bash
git add v2/training/metrics.py v2/tests/test_metrics.py
git commit -m "feat: add metric tracker for classification, regression, and ordinal modes"
```

---

### Task 5: Model Module — Heads and Backbones

**Files:**
- Create: `v2/models/heads.py`
- Create: `v2/models/cnet.py`
- Create: `v2/models/backbones.py`
- Create: `v2/tests/test_models.py`

**Step 1: Write the test**

`v2/tests/test_models.py`:
```python
"""Tests for model architectures."""

import pytest
import torch
from v2.models.backbones import get_backbone
from v2.models.heads import ClassificationHead, RegressionHead, OrdinalHead


@pytest.fixture
def dummy_input():
    """Batch of 2 images at 224x896."""
    return torch.randn(2, 3, 224, 896)


def test_cnet_backbone(dummy_input):
    backbone = get_backbone('cnet', image_size=(224, 896))
    features = backbone(dummy_input)
    assert features.dim() == 2  # (batch, feature_dim)
    assert features.shape[0] == 2


def test_resnet18_backbone(dummy_input):
    backbone = get_backbone('resnet18', pretrained=True)
    features = backbone(dummy_input)
    assert features.dim() == 2
    assert features.shape[0] == 2
    assert features.shape[1] == 512  # ResNet-18 feature dim


def test_classification_head():
    head = ClassificationHead(512, 12)
    features = torch.randn(2, 512)
    logits = head(features)
    assert logits.shape == (2, 12)


def test_regression_head():
    head = RegressionHead(512)
    features = torch.randn(2, 512)
    output = head(features)
    assert output.shape == (2,)


def test_ordinal_head():
    head = OrdinalHead(512, 12)
    features = torch.randn(2, 512)
    logits = head(features)
    assert logits.shape == (2, 11)  # K-1 thresholds


def test_full_forward_pass(dummy_input):
    """End-to-end: backbone + head."""
    backbone = get_backbone('resnet18', pretrained=False)
    head = ClassificationHead(512, 12)
    features = backbone(dummy_input)
    logits = head(features)
    assert logits.shape == (2, 12)
```

**Step 2: Run tests to verify they fail**

```bash
python -m pytest v2/tests/test_models.py -v
```

**Step 3: Implement heads**

`v2/models/heads.py`:
```python
"""Output heads for different label modes."""

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    def __init__(self, in_features, num_classes, dropout=0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(x)


class RegressionHead(nn.Module):
    def __init__(self, in_features, dropout=0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.head(x).squeeze(1)


class OrdinalHead(nn.Module):
    """CORAL ordinal regression head. Outputs K-1 logits."""

    def __init__(self, in_features, num_classes, dropout=0.3):
        super().__init__()
        self.num_thresholds = num_classes - 1
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.num_thresholds),
        )

    def forward(self, x):
        return self.head(x)
```

**Step 4: Implement backbones**

`v2/models/backbones.py`:
```python
"""Backbone feature extractors."""

import torch
import torch.nn as nn
import torchvision.models as models


class CNetBackbone(nn.Module):
    """Original CNet architecture refactored as a feature extractor."""

    def __init__(self, image_size=(224, 896), dropout=0.3):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=(5, 7), stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.layer1 = self._residual_block(32, 64, stride=1)
        self.layer2 = self._residual_block(64, 128, stride=2)
        self.layer3 = self._residual_block(128, 128, stride=2)

        # Calculate output feature dimension
        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size[0], image_size[1])
            out = self.layer3(self.layer2(self.layer1(self.initial(dummy))))
            self.feature_dim = out.numel()

        self.flatten = nn.Flatten()

    def _residual_block(self, in_ch, out_ch, stride):
        return _ResidualBlock(in_ch, out_ch, stride)

    @property
    def out_features(self):
        return self.feature_dim

    def forward(self, x):
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.flatten(x)


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)


class ResNetBackbone(nn.Module):
    """ResNet-18 pretrained backbone as feature extractor."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        # Remove the final FC layer — keep everything up to avgpool
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_dim = 512
        self.flatten = nn.Flatten()

    @property
    def out_features(self):
        return self.feature_dim

    def forward(self, x):
        x = self.features(x)
        return self.flatten(x)

    def freeze(self):
        """Freeze all backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze(self):
        """Unfreeze all backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = True


def get_backbone(name, image_size=(224, 896), pretrained=True, **kwargs):
    """Factory function for backbones."""
    if name == 'cnet':
        return CNetBackbone(image_size=image_size, **kwargs)
    elif name == 'resnet18':
        return ResNetBackbone(pretrained=pretrained)
    else:
        raise ValueError(f"Unknown backbone: {name}")
```

**Step 5: Run tests**

```bash
python -m pytest v2/tests/test_models.py -v
```

Expected: All pass.

**Step 6: Commit**

```bash
git add v2/models/ v2/tests/test_models.py
git commit -m "feat: add backbone (CNet, ResNet-18) and head (classification, regression, ordinal) modules"
```

---

### Task 6: Config System

**Files:**
- Create: `v2/configs/base.yaml`
- Create: `v2/configs/cnet_regression.yaml`
- Create: `v2/configs/resnet18_classification.yaml`
- Create: `v2/configs/resnet18_regression.yaml`
- Create: `v2/configs/resnet18_ordinal.yaml`
- Create: `v2/utils/config.py`
- Create: `v2/tests/test_config.py`

**Step 1: Write base config**

`v2/configs/base.yaml`:
```yaml
# Base configuration — all experiments inherit from this

data:
  labels_csv: "data/preprocessed_quidel_images/dfq_labels.csv"
  images_csv: "data/preprocessed_quidel_images/processed_images.csv"
  image_size: [224, 896]
  test_split: 0.2
  num_workers: 2

training:
  batch_size: 16
  num_epochs: 50
  early_stopping_patience: 10
  grad_clip: 1.0
  k_folds: 5
  seed: 42

optimizer:
  name: "adamw"
  lr: 0.0001
  weight_decay: 0.00005

scheduler:
  name: "reduce_on_plateau"
  factor: 0.5
  patience: 5
  min_lr: 0.000001

augmentation:
  horizontal_flip: true
  rotation_degrees: 5
  brightness: 0.2
  contrast: 0.2

wandb:
  project: "rdt-cnn-v2"
  enabled: true
```

**Step 2: Write experiment configs**

`v2/configs/cnet_regression.yaml`:
```yaml
# CNet baseline with regression (reproduces original approach with new preprocessing)
_base_: "base.yaml"

experiment:
  name: "cnet_regression_baseline"
  description: "Original CNet with improved preprocessing — regression baseline"

model:
  backbone: "cnet"
  pretrained: false
  label_mode: "regression"
  dropout: 0.4

training:
  num_epochs: 40
  batch_size: 16

optimizer:
  lr: 0.0001
```

`v2/configs/resnet18_classification.yaml`:
```yaml
_base_: "base.yaml"

experiment:
  name: "resnet18_classification"
  description: "ResNet-18 pretrained with classification head"

model:
  backbone: "resnet18"
  pretrained: true
  label_mode: "classification"
  dropout: 0.3
  freeze_epochs: 5  # freeze backbone for first N epochs

optimizer:
  lr: 0.0001
  lr_backbone: 0.00001  # lower LR for backbone after unfreezing
```

`v2/configs/resnet18_regression.yaml`:
```yaml
_base_: "base.yaml"

experiment:
  name: "resnet18_regression"
  description: "ResNet-18 pretrained with regression head (HuberLoss)"

model:
  backbone: "resnet18"
  pretrained: true
  label_mode: "regression"
  dropout: 0.3
  freeze_epochs: 5

optimizer:
  lr: 0.0001
  lr_backbone: 0.00001
```

`v2/configs/resnet18_ordinal.yaml`:
```yaml
_base_: "base.yaml"

experiment:
  name: "resnet18_ordinal"
  description: "ResNet-18 pretrained with CORAL ordinal regression"

model:
  backbone: "resnet18"
  pretrained: true
  label_mode: "ordinal"
  dropout: 0.3
  freeze_epochs: 5

optimizer:
  lr: 0.0001
  lr_backbone: 0.00001
```

**Step 3: Write config loader**

`v2/utils/config.py`:
```python
"""Configuration loading with base config inheritance."""

import yaml
from pathlib import Path
from copy import deepcopy


def deep_merge(base, override):
    """Recursively merge override dict into base dict."""
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(config_path):
    """
    Load a YAML config file with optional base config inheritance.

    If the config has a '_base_' key, the base config is loaded first
    and the current config is merged on top.
    """
    config_path = Path(config_path)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Handle inheritance
    if '_base_' in config:
        base_path = config_path.parent / config.pop('_base_')
        base_config = load_config(base_path)
        config = deep_merge(base_config, config)

    return config
```

**Step 4: Write test**

`v2/tests/test_config.py`:
```python
"""Tests for config loading."""

import pytest
from v2.utils.config import load_config


def test_load_base_config():
    config = load_config('v2/configs/base.yaml')
    assert config['training']['batch_size'] == 16
    assert config['data']['image_size'] == [224, 896]


def test_load_inherited_config():
    config = load_config('v2/configs/resnet18_ordinal.yaml')
    # Should have base values
    assert config['training']['batch_size'] == 16
    # Should have override values
    assert config['model']['backbone'] == 'resnet18'
    assert config['model']['label_mode'] == 'ordinal'


def test_deep_merge_preserves_base():
    config = load_config('v2/configs/cnet_regression.yaml')
    # Overridden
    assert config['training']['num_epochs'] == 40
    # Inherited from base
    assert config['training']['early_stopping_patience'] == 10
```

**Step 5: Run tests**

```bash
python -m pytest v2/tests/test_config.py -v
```

**Step 6: Commit**

```bash
git add v2/configs/ v2/utils/config.py v2/tests/test_config.py
git commit -m "feat: add YAML config system with base config inheritance"
```

---

## Phase 1 continued: Training Loop (Tasks 7-9)

### Task 7: W&B Logging Utility

**Files:**
- Create: `v2/utils/logging.py`

**Step 1: Implement W&B wrapper**

`v2/utils/logging.py`:
```python
"""Weights & Biases logging utility."""

import wandb
from pathlib import Path


class ExperimentLogger:
    """Thin wrapper around W&B for experiment tracking."""

    def __init__(self, config, enabled=True):
        self.enabled = enabled and config.get('wandb', {}).get('enabled', True)

        if self.enabled:
            wandb.init(
                project=config.get('wandb', {}).get('project', 'rdt-cnn-v2'),
                name=config.get('experiment', {}).get('name', 'unnamed'),
                config=config,
                reinit=True,
            )

    def log(self, metrics, step=None):
        if self.enabled:
            wandb.log(metrics, step=step)

    def log_confusion_matrix(self, y_true, y_pred, class_names=None):
        if self.enabled:
            wandb.log({
                "confusion_matrix": wandb.plot.confusion_matrix(
                    y_true=y_true, preds=y_pred, class_names=class_names
                )
            })

    def finish(self):
        if self.enabled:
            wandb.finish()
```

**Step 2: Commit**

```bash
git add v2/utils/logging.py
git commit -m "feat: add W&B experiment logger"
```

---

### Task 8: Unified Trainer

**Files:**
- Create: `v2/training/trainer.py`
- Create: `v2/tests/test_trainer.py`

**Step 1: Write the test**

`v2/tests/test_trainer.py`:
```python
"""Tests for the unified trainer."""

import pytest
import torch
from torch.utils.data import TensorDataset, DataLoader
from v2.training.trainer import Trainer


@pytest.fixture
def dummy_regression_loaders():
    """Create tiny dataloaders for regression smoke test."""
    X = torch.randn(32, 3, 224, 896)
    y = torch.randn(32)
    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=8)
    val_loader = DataLoader(dataset, batch_size=8)
    return train_loader, val_loader


def test_trainer_one_epoch(dummy_regression_loaders):
    """Smoke test: trainer runs one epoch without crashing."""
    train_loader, val_loader = dummy_regression_loaders
    config = {
        'model': {'backbone': 'cnet', 'label_mode': 'regression', 'dropout': 0.3, 'pretrained': False},
        'data': {'image_size': [224, 896]},
        'training': {'num_epochs': 1, 'grad_clip': 1.0, 'early_stopping_patience': 5},
        'optimizer': {'name': 'adamw', 'lr': 0.001, 'weight_decay': 0.0001},
        'scheduler': {'name': 'reduce_on_plateau', 'factor': 0.5, 'patience': 3, 'min_lr': 1e-6},
        'wandb': {'enabled': False},
        'experiment': {'name': 'test'},
    }
    trainer = Trainer(config, device='cpu')
    history = trainer.train(train_loader, val_loader)
    assert 'train_loss' in history
    assert len(history['train_loss']) == 1
```

**Step 2: Run to verify failure**

```bash
python -m pytest v2/tests/test_trainer.py -v
```

**Step 3: Implement trainer**

`v2/training/trainer.py`:
```python
"""Unified trainer supporting all label modes."""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm import tqdm

from v2.models.backbones import get_backbone
from v2.models.heads import ClassificationHead, RegressionHead, OrdinalHead
from v2.training.losses import get_loss_fn
from v2.training.metrics import MetricTracker
from v2.utils.logging import ExperimentLogger


class RDTModel(nn.Module):
    """Backbone + Head combined model."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


class Trainer:
    """Config-driven trainer for RDT concentration prediction."""

    def __init__(self, config, device='cuda', checkpoint_dir=None):
        self.config = config
        self.device = torch.device(device)
        self.label_mode = config['model']['label_mode']

        # Build model
        backbone = get_backbone(
            config['model']['backbone'],
            image_size=tuple(config['data']['image_size']),
            pretrained=config['model'].get('pretrained', False),
        )
        head = self._build_head(backbone.out_features, config)
        self.model = RDTModel(backbone, head).to(self.device)

        # Loss
        self.criterion = get_loss_fn(self.label_mode, num_classes=12)

        # Optimizer
        self.optimizer = self._build_optimizer(config)

        # Scheduler
        self.scheduler = self._build_scheduler(config)

        # Metrics
        self.metric_tracker = MetricTracker(self.label_mode)

        # Logging
        self.logger = ExperimentLogger(config, enabled=config.get('wandb', {}).get('enabled', True))

        # Checkpoint
        self.checkpoint_dir = Path(checkpoint_dir or 'v2/results')
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_loss = float('inf')

        # Early stopping
        self.patience = config['training'].get('early_stopping_patience', 10)
        self.patience_counter = 0

        # Freeze config
        self.freeze_epochs = config['model'].get('freeze_epochs', 0)

    def _build_head(self, in_features, config):
        dropout = config['model'].get('dropout', 0.3)
        if self.label_mode == 'classification':
            return ClassificationHead(in_features, 12, dropout=dropout)
        elif self.label_mode == 'regression':
            return RegressionHead(in_features, dropout=dropout)
        elif self.label_mode == 'ordinal':
            return OrdinalHead(in_features, 12, dropout=dropout)
        else:
            raise ValueError(f"Unknown label_mode: {self.label_mode}")

    def _build_optimizer(self, config):
        opt_config = config['optimizer']
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=opt_config['lr'],
            weight_decay=opt_config.get('weight_decay', 1e-5),
        )

    def _build_scheduler(self, config):
        sched_config = config.get('scheduler', {})
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=sched_config.get('factor', 0.5),
            patience=sched_config.get('patience', 5),
            min_lr=sched_config.get('min_lr', 1e-6),
        )

    def train(self, train_loader, val_loader):
        """Run full training loop. Returns history dict."""
        num_epochs = self.config['training']['num_epochs']
        grad_clip = self.config['training'].get('grad_clip', 1.0)
        history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}

        # Handle backbone freezing
        if self.freeze_epochs > 0 and hasattr(self.model.backbone, 'freeze'):
            self.model.backbone.freeze()

        for epoch in range(num_epochs):
            # Unfreeze backbone after freeze_epochs
            if epoch == self.freeze_epochs and hasattr(self.model.backbone, 'unfreeze'):
                self.model.backbone.unfreeze()
                # Optionally set lower LR for backbone
                lr_backbone = self.config['optimizer'].get('lr_backbone')
                if lr_backbone:
                    self.optimizer = torch.optim.AdamW([
                        {'params': self.model.backbone.parameters(), 'lr': lr_backbone},
                        {'params': self.model.head.parameters()},
                    ], lr=self.config['optimizer']['lr'],
                       weight_decay=self.config['optimizer'].get('weight_decay', 1e-5))

            # Train one epoch
            train_loss = self._train_epoch(train_loader, grad_clip)
            history['train_loss'].append(train_loss)

            # Validate
            val_loss, val_metrics = self._validate(val_loader)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_metrics.get('exact_accuracy', 0))
            history['lr'].append(self.optimizer.param_groups[0]['lr'])

            # Scheduler step
            self.scheduler.step(val_loss)

            # Logging
            log_dict = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'lr': self.optimizer.param_groups[0]['lr'],
            }
            log_dict.update({f'val_{k}': v for k, v in val_metrics.items()})
            self.logger.log(log_dict, step=epoch)

            print(f"Epoch {epoch+1}/{num_epochs} | "
                  f"Train Loss: {train_loss:.5f} | "
                  f"Val Loss: {val_loss:.5f} | "
                  f"Val Acc: {val_metrics.get('exact_accuracy', 0):.2f}%")

            # Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_loss, val_metrics)
            else:
                self.patience_counter += 1

            # Early stopping
            if self.patience_counter >= self.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        self.logger.finish()
        return history

    def _train_epoch(self, train_loader, grad_clip):
        self.model.train()
        total_loss = 0
        num_batches = 0

        for X, Y in tqdm(train_loader, desc="Training", leave=False):
            X, Y = X.to(self.device), Y.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(X)
            loss = self.criterion(output, Y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _validate(self, val_loader):
        self.model.eval()
        self.metric_tracker.reset()
        total_loss = 0
        num_batches = 0

        for X, Y in val_loader:
            X, Y = X.to(self.device), Y.to(self.device)
            output = self.model(X)
            loss = self.criterion(output, Y)
            total_loss += loss.item()
            num_batches += 1

            # Update metrics
            if self.label_mode == 'ordinal':
                self.metric_tracker.update(output, Y, is_logits=True)
            elif self.label_mode == 'classification':
                self.metric_tracker.update(output, Y)
            else:
                self.metric_tracker.update(output, Y)

        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.metric_tracker.compute()
        return avg_loss, metrics

    def _save_checkpoint(self, epoch, val_loss, metrics):
        name = self.config.get('experiment', {}).get('name', 'model')
        path = self.checkpoint_dir / f"{name}_best.pth"
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'metrics': metrics,
            'config': self.config,
        }, path)
        print(f"  Saved checkpoint: {path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        return checkpoint.get('metrics', {})
```

**Step 4: Run tests**

```bash
python -m pytest v2/tests/test_trainer.py -v -x --timeout=120
```

Expected: Pass (may be slow on CPU with 224x896 dummy data).

**Step 5: Commit**

```bash
git add v2/training/trainer.py v2/tests/test_trainer.py
git commit -m "feat: add unified trainer with early stopping, checkpointing, and W&B logging"
```

---

### Task 9: Training Script and Data Augmentation

**Files:**
- Create: `v2/scripts/train.py`
- Create: `v2/data/augmentation.py`

**Step 1: Implement augmentation**

`v2/data/augmentation.py`:
```python
"""Data augmentation transforms for training."""

from torchvision import transforms


def get_train_transform(config):
    """Build training augmentation pipeline from config."""
    aug_config = config.get('augmentation', {})
    transform_list = []

    if aug_config.get('horizontal_flip', False):
        transform_list.append(transforms.RandomHorizontalFlip())

    rotation = aug_config.get('rotation_degrees', 0)
    if rotation > 0:
        transform_list.append(transforms.RandomRotation(rotation))

    brightness = aug_config.get('brightness', 0)
    contrast = aug_config.get('contrast', 0)
    if brightness > 0 or contrast > 0:
        transform_list.append(transforms.ColorJitter(
            brightness=brightness, contrast=contrast
        ))

    if len(transform_list) == 0:
        return None

    return transforms.Compose(transform_list)


def get_val_transform():
    """Validation/test: no augmentation."""
    return None
```

**Step 2: Implement training script**

`v2/scripts/train.py`:
```python
"""Main training entry point. Usage: python -m v2.scripts.train --config v2/configs/resnet18_ordinal.yaml"""

import argparse
import torch
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, SubsetRandomSampler, WeightedRandomSampler

from v2.utils.config import load_config
from v2.data.datasets import RDTDataset
from v2.data.augmentation import get_train_transform, get_val_transform
from v2.training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description='Train RDT-CNN v2')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config')
    parser.add_argument('--device', type=str, default=None, help='Device override (cpu/cuda)')
    parser.add_argument('--no-wandb', action='store_true', help='Disable W&B logging')
    args = parser.parse_args()

    config = load_config(args.config)

    if args.no_wandb:
        config.setdefault('wandb', {})['enabled'] = False

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Set seed
    seed = config['training'].get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load dataset
    label_mode = config['model']['label_mode']
    image_size = tuple(config['data']['image_size'])

    train_transform = get_train_transform(config)

    dataset = RDTDataset(
        labels_csv=config['data']['labels_csv'],
        images_csv=config['data']['images_csv'],
        label_mode=label_mode,
        transform=train_transform,
        image_size=image_size,
    )

    val_dataset = RDTDataset(
        labels_csv=config['data']['labels_csv'],
        images_csv=config['data']['images_csv'],
        label_mode=label_mode,
        transform=get_val_transform(),
        image_size=image_size,
    )

    # K-fold cross-validation
    k = config['training'].get('k_folds', 5)
    batch_size = config['training']['batch_size']
    num_workers = config['data'].get('num_workers', 0)

    # Stratified split: hold out test set first
    test_split = config['data'].get('test_split', 0.2)
    n = len(dataset)
    indices = np.arange(n)
    np.random.shuffle(indices)
    test_size = int(n * test_split)
    test_indices = indices[:test_size]
    train_val_indices = indices[test_size:]

    test_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        sampler=SubsetRandomSampler(test_indices),
        num_workers=num_workers,
    )

    # K-fold on train_val
    kfold = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    stratify_labels = np.array(dataset.targets)[train_val_indices]

    all_fold_results = []

    for fold, (train_ids, val_ids) in enumerate(kfold.split(train_val_indices, stratify_labels)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}/{k}")
        print(f"{'='*60}")

        # Map fold indices back to dataset indices
        fold_train_indices = train_val_indices[train_ids]
        fold_val_indices = train_val_indices[val_ids]

        # Weighted sampling for training
        sample_weights = dataset.get_sample_weights()
        train_weights = sample_weights[fold_train_indices]
        train_sampler = WeightedRandomSampler(train_weights, len(train_weights))

        train_loader = DataLoader(
            dataset, batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size,
            sampler=SubsetRandomSampler(fold_val_indices),
            num_workers=num_workers,
        )

        # Update experiment name for this fold
        fold_config = {**config}
        fold_config['experiment'] = {
            **config.get('experiment', {}),
            'name': f"{config.get('experiment', {}).get('name', 'exp')}_fold{fold}",
        }

        # Train
        checkpoint_dir = Path('v2/results') / config.get('experiment', {}).get('name', 'exp')
        trainer = Trainer(fold_config, device=device, checkpoint_dir=str(checkpoint_dir))
        history = trainer.train(train_loader, val_loader)

        # Evaluate on test set
        _, test_metrics = trainer._validate(test_loader)
        print(f"Fold {fold + 1} Test Metrics: {test_metrics}")

        all_fold_results.append({
            'fold': fold,
            'history': history,
            'test_metrics': test_metrics,
        })

    # Summary
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    for result in all_fold_results:
        acc = result['test_metrics'].get('exact_accuracy', 0)
        print(f"  Fold {result['fold'] + 1}: {acc:.2f}%")

    avg_acc = np.mean([r['test_metrics'].get('exact_accuracy', 0) for r in all_fold_results])
    print(f"  Average: {avg_acc:.2f}%")


if __name__ == '__main__':
    main()
```

**Step 3: Commit**

```bash
git add v2/scripts/train.py v2/data/augmentation.py
git commit -m "feat: add training script with k-fold CV, augmentation, and weighted sampling"
```

---

## Phase 1 Final: Run Experiments (Tasks 10-11)

### Task 10: Run CNet Regression Baseline

**Step 1: Run training**

```bash
cd C:/Users/danny/Documents/School/Spr2022/Project563
python -m v2.scripts.train --config v2/configs/cnet_regression.yaml --no-wandb
```

Watch for: Does it train? Does loss decrease? What accuracy does it reach?

**Step 2: Record baseline result in results directory**

Save output metrics. This is the "after improved preprocessing" baseline to compare against the original 46.8%.

---

### Task 11: Run ResNet-18 Experiments (all 3 loss strategies)

**Step 1: Run classification**

```bash
python -m v2.scripts.train --config v2/configs/resnet18_classification.yaml --no-wandb
```

**Step 2: Run regression**

```bash
python -m v2.scripts.train --config v2/configs/resnet18_regression.yaml --no-wandb
```

**Step 3: Run ordinal**

```bash
python -m v2.scripts.train --config v2/configs/resnet18_ordinal.yaml --no-wandb
```

**Step 4: Compare results across all 4 experiments**

Create a summary table of: CNet regression vs ResNet-18 {classification, regression, ordinal}.

---

## Notes for Implementation

- **Image paths in CSV:** The `processed_images.csv` has `original_path` and `processed_path` columns. The `dfq_labels.csv` in the preprocessed folder has the dilution indices. These need to be aligned — both should be in the same row order.
- **Labels file alignment:** Verify that `dfq_labels.csv` rows align with `processed_images.csv` rows before training. The existing `loadQuideldata.py` generates these, so they should match, but verify.
- **GPU memory:** ResNet-18 at 224x896 with batch_size=16 should fit in 4GB VRAM. If OOM, reduce to batch_size=8.
- **Ordinal label direction:** Higher dilution_idx = lower concentration. Verify the ordinal encoding direction makes sense biologically (class 0 = negative = lowest concentration).
