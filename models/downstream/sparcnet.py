# models/downstream/sparcnet.py
from __future__ import annotations

from collections import OrderedDict
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseLayer(nn.Sequential):
    """Densely connected layer used in SPaRCNet."""

    def __init__(
        self,
        input_channels: int,
        growth_rate: int,
        bn_size: int,
        drop_rate: float = 0.5,
        conv_bias: bool = True,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        if batch_norm:
            self.add_module("norm1", nn.BatchNorm1d(input_channels)),
        self.add_module("elu1", nn.ELU()),
        self.add_module(
            "conv1",
            nn.Conv1d(
                input_channels,
                bn_size * growth_rate,
                kernel_size=1,
                stride=1,
                bias=conv_bias,
            ),
        ),
        if batch_norm:
            self.add_module("norm2", nn.BatchNorm1d(bn_size * growth_rate)),
        self.add_module("elu2", nn.ELU()),
        self.add_module(
            "conv2",
            nn.Conv1d(
                bn_size * growth_rate,
                growth_rate,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=conv_bias,
            ),
        ),
        self.drop_rate = drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        new_features = super().forward(x)
        new_features = F.dropout(new_features, p=self.drop_rate, training=self.training)
        return torch.cat([x, new_features], dim=1)


class DenseBlock(nn.Sequential):
    """Stack multiple dense layers."""

    def __init__(
        self,
        num_layers: int,
        input_channels: int,
        growth_rate: int,
        bn_size: int,
        drop_rate: float = 0.5,
        conv_bias: bool = True,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        for idx_layer in range(num_layers):
            layer = DenseLayer(
                input_channels + idx_layer * growth_rate,
                growth_rate,
                bn_size,
                drop_rate,
                conv_bias,
                batch_norm,
            )
            self.add_module(f"denselayer{idx_layer + 1}", layer)


class TransitionLayer(nn.Sequential):
    """Pooling transition layer."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        conv_bias: bool = True,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        if batch_norm:
            self.add_module("norm", nn.BatchNorm1d(input_channels))
        self.add_module("elu", nn.ELU())
        self.add_module(
            "conv",
            nn.Conv1d(
                input_channels,
                output_channels,
                kernel_size=1,
                stride=1,
                bias=conv_bias,
            ),
        )
        self.add_module("pool", nn.AvgPool1d(kernel_size=2, stride=2))


class SPaRCNet(nn.Module):
    """
    1D CNN model for biosignal classification.
    Source: Jing et al., Neurology 2023 (seizure classification).
    """

    def __init__(
        self,
        in_channels: int = 16,
        sample_length: int = 2000,
        n_classes: int = 2,
        block_layers: int = 4,
        growth_rate: int = 16,
        bn_size: int = 16,
        drop_rate: float = 0.5,
        conv_bias: bool = True,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        out_channels = 2 ** (math.floor(np.log2(in_channels)) + 1)
        first_conv = OrderedDict(
            [
                (
                    "conv0",
                    nn.Conv1d(
                        in_channels,
                        out_channels,
                        kernel_size=7,
                        stride=2,
                        padding=3,
                        bias=conv_bias,
                    ),
                )
            ]
        )
        if batch_norm:
            first_conv["norm0"] = nn.BatchNorm1d(out_channels)
        first_conv["elu0"] = nn.ELU()
        first_conv["pool0"] = nn.AvgPool1d(kernel_size=3, stride=2, padding=1)
        self.features = nn.Sequential(first_conv)

        num_layers = int(math.log2(sample_length)) - 2
        curr_channels = out_channels
        for i in range(num_layers):
            dense_out_channels = curr_channels + block_layers * growth_rate
            self.features.add_module(
                f"denseblock{i + 1}",
                DenseBlock(
                    num_layers=block_layers,
                    input_channels=curr_channels,
                    growth_rate=growth_rate,
                    bn_size=bn_size,
                    drop_rate=drop_rate,
                    conv_bias=conv_bias,
                    batch_norm=batch_norm,
                ),
            )
            if i != num_layers - 1:
                trans_out = dense_out_channels // 2
                self.features.add_module(
                    f"transition{i + 1}",
                    TransitionLayer(
                        input_channels=dense_out_channels,
                        output_channels=trans_out,
                        conv_bias=conv_bias,
                        batch_norm=batch_norm,
                    ),
                )
                curr_channels = trans_out
            else:
                curr_channels = dense_out_channels

        self.classifier = nn.Linear(curr_channels, n_classes)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                n = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        feats = self.features(x)
        pooled = F.adaptive_avg_pool1d(feats, 1).view(feats.size(0), -1)
        return self.classifier(pooled)


class SPaRCNetModel(nn.Module):
    """Thin wrapper to align with downstream training code."""

    def __init__(
        self,
        *,
        n_outputs: int,
        in_channels_eeg: int = 16,
        sample_length: int = 2000,
        block_layers: int = 4,
        growth_rate: int = 16,
        bn_size: int = 16,
        drop_rate: float = 0.5,
        conv_bias: bool = True,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = SPaRCNet(
            in_channels=in_channels_eeg,
            sample_length=sample_length,
            n_classes=n_outputs,
            block_layers=block_layers,
            growth_rate=growth_rate,
            bn_size=bn_size,
            drop_rate=drop_rate,
            conv_bias=conv_bias,
            batch_norm=batch_norm,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
