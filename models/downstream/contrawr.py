# models/downstream/contrawr.py
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Convolutional Residual Block 2D with optional downsampling/pooling."""

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1, downsample: bool = False, pooling: bool = False
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.maxpool = nn.MaxPool2d(3, stride=stride, padding=1)
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.downsampleOrNot = downsample
        self.pooling = pooling
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsampleOrNot:
            residual = self.downsample(x)
        out += residual
        if self.pooling:
            out = self.maxpool(out)
        out = self.dropout(out)
        return out


class ContraWR(nn.Module):
    """ContraWR backbone (STFT + 2D conv blocks)."""

    def __init__(self, in_channels: int = 16, n_classes: int = 6, fft: int = 200, steps: int = 20) -> None:
        super().__init__()
        self.fft = fft
        self.steps = steps
        self.conv1 = ResBlock(in_channels, 32, 2, True, True)
        self.conv2 = ResBlock(32, 64, 2, True, True)
        self.conv3 = ResBlock(64, 128, 2, True, True)
        self.conv4 = ResBlock(128, 256, 2, True, True)

        self.classifier = nn.Sequential(
            nn.ELU(),
            nn.Linear(256, n_classes),
        )

    def torch_stft(self, x: torch.Tensor) -> torch.Tensor:
        signal = []
        for s in range(x.shape[1]):
            spectral = torch.stft(
                x[:, s, :],
                n_fft=self.fft,
                hop_length=self.fft // self.steps,
                win_length=self.fft,
                normalized=True,
                center=True,
                onesided=True,
                return_complex=True,
            )
            signal.append(spectral)
        stacked = torch.stack(signal).permute(1, 0, 2, 3)
        return torch.abs(stacked)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = self.torch_stft(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x).squeeze(-1).squeeze(-1)
        return self.classifier(x)


class ContraWRModel(nn.Module):
    """Thin wrapper to align with downstream training code."""

    def __init__(
        self,
        *,
        n_outputs: int,
        in_channels_eeg: int = 16,
        fft: int = 200,
        steps: int = 20,
    ) -> None:
        super().__init__()
        self.backbone = ContraWR(
            in_channels=in_channels_eeg,
            n_classes=n_outputs,
            fft=fft,
            steps=steps,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
