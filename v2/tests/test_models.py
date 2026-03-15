"""Tests for backbone and head modules."""

import pytest
import torch

from v2.models.backbones import CNetBackbone, ResNetBackbone, get_backbone
from v2.models.heads import ClassificationHead, OrdinalHead, RegressionHead

BATCH_SIZE = 2
IMAGE_SIZE = (224, 896)
NUM_CLASSES = 12


@pytest.fixture
def dummy_input():
    return torch.randn(BATCH_SIZE, 3, *IMAGE_SIZE)


# ---- Backbone tests ----


class TestCNetBackbone:
    def test_output_shape(self, dummy_input):
        backbone = CNetBackbone(image_size=IMAGE_SIZE)
        out = backbone(dummy_input)
        assert out.dim() == 2
        assert out.shape[0] == BATCH_SIZE
        assert out.shape[1] == backbone.out_features

    def test_out_features_property(self):
        backbone = CNetBackbone(image_size=IMAGE_SIZE)
        assert isinstance(backbone.out_features, int)
        assert backbone.out_features > 0


class TestResNetBackbone:
    def test_output_shape(self, dummy_input):
        backbone = ResNetBackbone(pretrained=False)
        out = backbone(dummy_input)
        assert out.shape == (BATCH_SIZE, 512)

    def test_out_features_property(self):
        backbone = ResNetBackbone(pretrained=False)
        assert backbone.out_features == 512

    def test_freeze_unfreeze(self):
        backbone = ResNetBackbone(pretrained=False)
        backbone.freeze()
        for p in backbone.features.parameters():
            assert not p.requires_grad
        backbone.unfreeze()
        for p in backbone.features.parameters():
            assert p.requires_grad


class TestGetBackbone:
    def test_cnet(self):
        backbone = get_backbone("cnet", image_size=IMAGE_SIZE)
        assert isinstance(backbone, CNetBackbone)

    def test_resnet18(self):
        backbone = get_backbone("resnet18", pretrained=False)
        assert isinstance(backbone, ResNetBackbone)

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            get_backbone("unknown_backbone")


# ---- Head tests ----


class TestClassificationHead:
    def test_output_shape(self):
        head = ClassificationHead(in_features=256, num_classes=NUM_CLASSES)
        x = torch.randn(BATCH_SIZE, 256)
        out = head(x)
        assert out.shape == (BATCH_SIZE, NUM_CLASSES)


class TestRegressionHead:
    def test_output_shape(self):
        head = RegressionHead(in_features=256)
        x = torch.randn(BATCH_SIZE, 256)
        out = head(x)
        assert out.shape == (BATCH_SIZE,)


class TestOrdinalHead:
    def test_output_shape(self):
        head = OrdinalHead(in_features=256, num_classes=NUM_CLASSES)
        x = torch.randn(BATCH_SIZE, 256)
        out = head(x)
        assert out.shape == (BATCH_SIZE, NUM_CLASSES - 1)


# ---- End-to-end tests ----


class TestEndToEnd:
    @pytest.mark.parametrize(
        "head_cls,head_kwargs,expected_last_dim",
        [
            (ClassificationHead, {"num_classes": NUM_CLASSES}, NUM_CLASSES),
            (RegressionHead, {}, None),  # scalar output
            (OrdinalHead, {"num_classes": NUM_CLASSES}, NUM_CLASSES - 1),
        ],
    )
    def test_cnet_with_heads(
        self, dummy_input, head_cls, head_kwargs, expected_last_dim
    ):
        backbone = CNetBackbone(image_size=IMAGE_SIZE)
        head = head_cls(in_features=backbone.out_features, **head_kwargs)
        features = backbone(dummy_input)
        out = head(features)
        assert out.shape[0] == BATCH_SIZE
        if expected_last_dim is not None:
            assert out.shape == (BATCH_SIZE, expected_last_dim)
        else:
            assert out.shape == (BATCH_SIZE,)

    def test_resnet_with_classification_head(self, dummy_input):
        backbone = ResNetBackbone(pretrained=False)
        head = ClassificationHead(
            in_features=backbone.out_features, num_classes=NUM_CLASSES
        )
        features = backbone(dummy_input)
        out = head(features)
        assert out.shape == (BATCH_SIZE, NUM_CLASSES)
