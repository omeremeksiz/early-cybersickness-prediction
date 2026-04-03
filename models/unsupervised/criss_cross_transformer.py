# models/unsupervised/criss_cross_transformer.py
from __future__ import annotations

import copy
from typing import Callable, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _clone_module(module: nn.Module, count: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(count)])


class TransformerEncoder(nn.Module):
    """Minimal encoder implementation tailored for CBraMod."""

    def __init__(self, encoder_layer: nn.Module, num_layers: int, norm: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.layers = _clone_module(encoder_layer, num_layers)
        self.norm = norm

    def forward(self, src: Tensor) -> Tensor:
        output = src
        for layer in self.layers:
            output = layer(output)
        if self.norm is not None:
            output = self.norm(output)
        return output


class TransformerEncoderLayer(nn.Module):
    """Cross-attention block that alternates over spatial and temporal dimensions."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Callable[[Tensor], Tensor] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be divisible by 2.")
        if nhead % 2 != 0:
            raise ValueError("nhead must be divisible by 2.")

        half_dim = d_model // 2
        half_heads = nhead // 2

        self.self_attn_s = nn.MultiheadAttention(
            half_dim,
            half_heads,
            dropout=dropout,
            batch_first=batch_first,
        )
        self.self_attn_t = nn.MultiheadAttention(
            half_dim,
            half_heads,
            dropout=dropout,
            batch_first=batch_first,
        )

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.activation = activation

    def forward(self, src: Tensor) -> Tensor:
        x = src
        x = x + self._self_attention(self.norm1(x))
        x = x + self._feed_forward(self.norm2(x))
        return x

    def _self_attention(self, hidden: Tensor) -> Tensor:
        batch, channels, patches, width = hidden.shape
        half = width // 2

        spatial = hidden[:, :, :, :half].transpose(1, 2).contiguous()
        spatial = spatial.view(batch * patches, channels, half)
        spatial, _ = self.self_attn_s(spatial, spatial, spatial, need_weights=False)
        spatial = spatial.view(batch, patches, channels, half).transpose(1, 2)

        temporal = hidden[:, :, :, half:].contiguous()
        temporal = temporal.view(batch * channels, patches, half)
        temporal, _ = self.self_attn_t(temporal, temporal, temporal, need_weights=False)
        temporal = temporal.view(batch, channels, patches, half)

        attended = torch.cat((spatial, temporal), dim=3)
        return self.dropout1(attended)

    def _feed_forward(self, hidden: Tensor) -> Tensor:
        hidden = self.linear2(self.dropout(self.activation(self.linear1(hidden))))
        return self.dropout2(hidden)
