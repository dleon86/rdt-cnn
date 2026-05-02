"""RDT Dataset for Quidel LFA strip images with multiple label modes."""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

from v2.data.constants import (
    CONCENTRATION_MAP,
    CLASS_NAMES,
    NUM_DILUTION_CLASSES,
    NUM_ALL_CLASSES,
    dilution_to_log2,
)


class RDTDataset(Dataset):
    """Dataset for Rapid Diagnostic Test strip images.

    Supports three label modes:
      - classification: integer dilution class (0..12), dtype torch.long
      - regression: log2(concentration + 0.001), dtype torch.float32
      - ordinal: K-1 binary vector where label[k] = 1 if dilution_idx > k

    Args:
        dataset_csv: Path to aligned CSV with columns:
            processed_path, dilution, concentration_ngml, log2_concentration
        label_mode: One of 'classification', 'regression', 'ordinal'.
        transform: Optional torchvision transform to apply to images.
        image_size: Tuple (H, W) to resize images to.
    """

    def __init__(
        self,
        dataset_csv: str,
        label_mode: str = "classification",
        transform=None,
        image_size=(224, 896),
        num_classes=None,
    ):
        assert label_mode in ("classification", "regression", "ordinal"), (
            f"Unknown label_mode: {label_mode}"
        )
        self.label_mode = label_mode
        self.transform = transform
        self.image_size = image_size  # (H, W)

        # --- Load aligned dataset ---
        df = pd.read_csv(dataset_csv)
        self.image_paths = df["processed_path"].astype(str).tolist()
        self.labels = df["dilution"].astype(int).tolist()

        # targets attribute stores dilution indices (for stratified splitting)
        self.targets = list(self.labels)

        # Number of classes: use provided value or infer from data
        if num_classes is not None:
            self.num_classes = num_classes
        else:
            self.num_classes = max(self.labels) + 1

        # Class metadata
        self.classes = CLASS_NAMES
        self.class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # --- Load image ---
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        # Resize to (H, W); PIL.resize takes (W, H)
        image = image.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)

        # Apply augmentation transforms (on PIL image) if provided
        if self.transform is not None:
            image = self.transform(image)

        # Convert PIL to tensor [0, 1]
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        # --- Label ---
        dilution_idx = self.labels[idx]

        if self.label_mode == "classification":
            label = torch.tensor(dilution_idx, dtype=torch.long)
        elif self.label_mode == "regression":
            label = torch.tensor(
                dilution_to_log2(dilution_idx), dtype=torch.float32
            )
        elif self.label_mode == "ordinal":
            # K-1 binary vector: label[k] = 1 if dilution_idx > k
            K = self.num_classes
            label = torch.zeros(K - 1, dtype=torch.float32)
            for k in range(K - 1):
                if dilution_idx > k:
                    label[k] = 1.0
        else:
            raise ValueError(f"Unknown label_mode: {self.label_mode}")

        return image, label

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def get_class_weights(self) -> torch.Tensor:
        """Inverse-frequency class weights for cross-entropy loss.

        Returns tensor of shape (NUM_ALL_CLASSES,).
        """
        targets_t = torch.tensor(self.targets, dtype=torch.long)
        counts = torch.bincount(targets_t, minlength=self.num_classes).float()
        # Avoid division by zero for classes not present
        counts = counts.clamp(min=1.0)
        weights = 1.0 / counts
        # Normalise so they sum to num_classes
        weights = weights * (self.num_classes / weights.sum())
        return weights

    def get_sample_weights(self) -> torch.Tensor:
        """Per-sample weight (for WeightedRandomSampler).

        Returns tensor of shape (len(self),).
        """
        class_weights = self.get_class_weights()
        return class_weights[torch.tensor(self.targets, dtype=torch.long)]
