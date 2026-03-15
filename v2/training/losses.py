"""Loss functions for classification, regression, and ordinal regression."""

import torch
import torch.nn as nn


class CoralOrdinalLoss(nn.Module):
    """CORAL ordinal regression loss. Sum of K-1 binary cross-entropy losses."""
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets)


def get_loss_fn(label_mode, num_classes=12, class_weights=None):
    if label_mode == 'classification':
        return nn.CrossEntropyLoss(weight=class_weights)
    elif label_mode == 'regression':
        return nn.HuberLoss(delta=1.0)
    elif label_mode == 'ordinal':
        return CoralOrdinalLoss()
    else:
        raise ValueError(f"Unknown label_mode: {label_mode}")
