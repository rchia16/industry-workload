"""A compact PyTorch implementation of EEGNet."""

from __future__ import annotations

import torch
from torch import nn


class EEGNet(nn.Module):
    """EEGNet for four-second, 250 Hz EEG windows."""

    def __init__(
        self,
        n_classes: int,
        n_channels: int = 58,
        n_samples: int = 1000,
        f1: int = 8,
        depth_multiplier: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        f2 = f1 * depth_multiplier
        self.features = nn.Sequential(
            nn.Conv2d(1, f1, (1, 125), padding="same", bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(
                f1,
                f2,
                (n_channels, 1),
                groups=f1,
                bias=False,
            ),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(
                f2,
                f2,
                (1, 31),
                padding="same",
                groups=f2,
                bias=False,
            ),
            nn.Conv2d(f2, f2, (1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            size = self.features(torch.zeros(1, 1, n_channels, n_samples)).numel()
        self.classifier = nn.Linear(size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(torch.flatten(x, start_dim=1))

    @torch.no_grad()
    def constrain_weights(self) -> None:
        """Apply the max-norm constraints used by EEGNet."""
        spatial = self.features[2].weight
        spatial_norm = spatial.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8)
        spatial_scale = torch.clamp(1.0 / spatial_norm, max=1.0)
        spatial.mul_(spatial_scale.view(-1, 1, 1, 1))

        dense_norm = self.classifier.weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
        dense_scale = torch.clamp(0.25 / dense_norm, max=1.0)
        self.classifier.weight.mul_(dense_scale)
