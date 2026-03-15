"""Tests for loss functions module."""

import torch
import pytest
from v2.training.losses import get_loss_fn, CoralOrdinalLoss


class TestClassificationLoss:
    def test_cross_entropy_positive_scalar(self):
        loss_fn = get_loss_fn('classification', num_classes=12)
        logits = torch.randn(4, 12)
        targets = torch.randint(0, 12, (4,))
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0, "Loss should be a scalar"
        assert loss.item() > 0, "Loss should be positive"

    def test_cross_entropy_with_class_weights(self):
        weights = torch.ones(12)
        loss_fn = get_loss_fn('classification', num_classes=12, class_weights=weights)
        logits = torch.randn(4, 12)
        targets = torch.randint(0, 12, (4,))
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0, "Loss should be a scalar"
        assert loss.item() > 0, "Loss should be positive"


class TestRegressionLoss:
    def test_huber_positive_scalar(self):
        loss_fn = get_loss_fn('regression')
        preds = torch.randn(4, 1).float()
        targets = torch.randn(4, 1).float()
        loss = loss_fn(preds, targets)
        assert loss.dim() == 0, "Loss should be a scalar"
        assert loss.item() > 0, "Loss should be positive"


class TestOrdinalLoss:
    def test_coral_positive_scalar(self):
        loss_fn = get_loss_fn('ordinal')
        logits = torch.randn(4, 11)
        targets = torch.randint(0, 2, (4, 11)).float()
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0, "Loss should be a scalar"
        assert loss.item() > 0, "Loss should be positive"


class TestGetLossFnErrors:
    def test_unknown_label_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown label_mode"):
            get_loss_fn('invalid_mode')
