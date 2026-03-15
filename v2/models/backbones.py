"""Backbone feature extractors for RDT CNN models."""

from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as models


class ResidualBlock(nn.Module):
    """Residual block: conv -> bn -> relu -> conv -> bn + shortcut -> relu."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = nn.ReLU(inplace=True)(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(residual)
        out = nn.ReLU(inplace=True)(out)
        return out


class CNetBackbone(nn.Module):
    """Original CNet architecture used as a feature extractor.

    Extracts flattened features from RDT strip images.
    """

    def __init__(self, image_size: Tuple[int, int] = (224, 896)):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=(5, 7), stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.layer1 = ResidualBlock(32, 64, stride=1)
        self.layer2 = ResidualBlock(64, 128, stride=2)
        self.layer3 = ResidualBlock(128, 128, stride=2)

        # Calculate flattened feature dimension with a dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size[0], image_size[1])
            x = self.initial(dummy)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            self._out_features = x.numel() // x.size(0)

    @property
    def out_features(self) -> int:
        return self._out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x.view(x.size(0), -1)
        return x


class ResNetBackbone(nn.Module):
    """ResNet-18 backbone (minus final FC layer) as feature extractor."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        resnet = models.resnet18(pretrained=pretrained)
        # Everything except the final FC layer
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self._out_features = 512

    @property
    def out_features(self) -> int:
        return self._out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x

    def freeze(self) -> None:
        """Freeze all backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze(self) -> None:
        """Unfreeze all backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = True


def get_backbone(
    name: str,
    image_size: Tuple[int, int] = (224, 896),
    pretrained: bool = True,
) -> nn.Module:
    """Factory function to create a backbone by name.

    Args:
        name: Backbone name - 'cnet' or 'resnet18'.
        image_size: Input image size (H, W). Used by CNet only.
        pretrained: Whether to use pretrained weights. Used by ResNet only.

    Returns:
        A backbone module with an ``out_features`` property.
    """
    name = name.lower()
    if name == "cnet":
        return CNetBackbone(image_size=image_size)
    elif name in ("resnet18", "resnet"):
        return ResNetBackbone(pretrained=pretrained)
    else:
        raise ValueError(f"Unknown backbone: {name}. Choose 'cnet' or 'resnet18'.")
