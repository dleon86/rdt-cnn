"""Tests for v2.data.datasets module."""

import os
import pytest
import torch
import numpy as np

from v2.data.constants import NUM_DILUTION_CLASSES, NUM_ALL_CLASSES, dilution_to_log2
from v2.data.datasets import RDTDataset


# Paths relative to project root
LABELS_CSV = os.path.join("data", "preprocessed_quidel_images", "dfq_labels.csv")
IMAGES_CSV = os.path.join("data", "preprocessed_quidel_images", "processed_images.csv")


@pytest.fixture(scope="module")
def clf_dataset():
    return RDTDataset(LABELS_CSV, IMAGES_CSV, label_mode="classification")


@pytest.fixture(scope="module")
def reg_dataset():
    return RDTDataset(LABELS_CSV, IMAGES_CSV, label_mode="regression")


@pytest.fixture(scope="module")
def ord_dataset():
    return RDTDataset(LABELS_CSV, IMAGES_CSV, label_mode="ordinal")


# ------------------------------------------------------------------
# Length
# ------------------------------------------------------------------


class TestDatasetLength:
    def test_length_greater_than_1000(self, clf_dataset):
        assert len(clf_dataset) > 1000, f"Dataset too small: {len(clf_dataset)}"

    def test_targets_length_matches(self, clf_dataset):
        assert len(clf_dataset.targets) == len(clf_dataset)


# ------------------------------------------------------------------
# Classification labels
# ------------------------------------------------------------------


class TestClassificationLabels:
    def test_label_dtype(self, clf_dataset):
        _, label = clf_dataset[0]
        assert label.dtype == torch.long

    def test_label_shape(self, clf_dataset):
        _, label = clf_dataset[0]
        assert label.shape == ()  # scalar

    def test_label_range(self, clf_dataset):
        for i in range(min(50, len(clf_dataset))):
            _, label = clf_dataset[i]
            assert 0 <= label.item() < NUM_ALL_CLASSES


# ------------------------------------------------------------------
# Regression labels
# ------------------------------------------------------------------


class TestRegressionLabels:
    def test_label_dtype(self, reg_dataset):
        _, label = reg_dataset[0]
        assert label.dtype == torch.float32

    def test_label_shape(self, reg_dataset):
        _, label = reg_dataset[0]
        assert label.shape == ()  # scalar

    def test_label_range(self, reg_dataset):
        for i in range(min(50, len(reg_dataset))):
            _, label = reg_dataset[i]
            assert -15.0 <= label.item() <= 10.0, (
                f"Regression label {label.item()} out of range at idx {i}"
            )


# ------------------------------------------------------------------
# Ordinal labels
# ------------------------------------------------------------------


class TestOrdinalLabels:
    def test_label_shape(self, ord_dataset):
        _, label = ord_dataset[0]
        assert label.shape == (NUM_DILUTION_CLASSES - 1,)

    def test_label_dtype(self, ord_dataset):
        _, label = ord_dataset[0]
        assert label.dtype == torch.float32

    def test_monotonicity(self, ord_dataset):
        """Ordinal labels should be monotonically non-increasing: 1,1,...,1,0,...,0."""
        for i in range(min(50, len(ord_dataset))):
            _, label = ord_dataset[i]
            vals = label.numpy()
            # Once a 0 appears, all subsequent values must be 0
            found_zero = False
            for v in vals:
                if found_zero:
                    assert v == 0.0, f"Non-monotonic ordinal label at idx {i}: {vals}"
                if v == 0.0:
                    found_zero = True


# ------------------------------------------------------------------
# Weights
# ------------------------------------------------------------------


class TestWeights:
    def test_class_weights_shape(self, clf_dataset):
        w = clf_dataset.get_class_weights()
        assert w.shape == (NUM_ALL_CLASSES,)

    def test_class_weights_positive(self, clf_dataset):
        w = clf_dataset.get_class_weights()
        assert (w > 0).all()

    def test_sample_weights_shape(self, clf_dataset):
        w = clf_dataset.get_sample_weights()
        assert w.shape == (len(clf_dataset),)

    def test_sample_weights_positive(self, clf_dataset):
        w = clf_dataset.get_sample_weights()
        assert (w > 0).all()


# ------------------------------------------------------------------
# Image tensor
# ------------------------------------------------------------------


class TestImageTensor:
    def test_image_shape(self, clf_dataset):
        image, _ = clf_dataset[0]
        assert image.shape == (3, 224, 896)

    def test_image_range(self, clf_dataset):
        image, _ = clf_dataset[0]
        assert image.min() >= 0.0
        assert image.max() <= 1.0
