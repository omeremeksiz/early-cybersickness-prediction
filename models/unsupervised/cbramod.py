# models/unsupervised/cbramod.py
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from .criss_cross_transformer import TransformerEncoder, TransformerEncoderLayer


class PatchEmbedding(nn.Module):
    """Hybrid convolutional + spectral embedding used in CBraMod."""

    def __init__(self, in_dim: int, out_dim: int, d_model: int, seq_len: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len

        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)

        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, kernel_size=(1, 49), stride=(1, 25), padding=(0, 24)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )

        self.spectral_proj = nn.Sequential(
            nn.Linear((in_dim // 2) + 1, d_model),
            nn.Dropout(0.1),
        )

        self.positional_encoding = nn.Sequential(
            nn.Conv2d(
                d_model,
                d_model,
                kernel_size=(19, 7),
                stride=(1, 1),
                padding=(9, 3),
                groups=d_model,
            ),
        )

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        batch, channels, patch_num, patch_size = x.shape
        if mask is not None:
            masked = x.clone()
            masked[mask.bool()] = self.mask_encoding
        else:
            masked = x

        merged = masked.view(batch, 1, channels * patch_num, patch_size)
        conv_features = self.proj_in(merged)
        conv_features = conv_features.permute(0, 2, 1, 3).contiguous()
        conv_features = conv_features.view(batch, channels, patch_num, self.d_model)

        spectral = masked.view(batch * channels * patch_num, patch_size)
        spectral = torch.fft.rfft(spectral, dim=-1, norm="forward")
        spectral = torch.abs(spectral).view(batch, channels, patch_num, -1)
        spectral = self.spectral_proj(spectral)

        patch_emb = conv_features + spectral

        pos = self.positional_encoding(patch_emb.permute(0, 3, 1, 2))
        pos = pos.permute(0, 2, 3, 1)
        patch_emb = patch_emb + pos
        return patch_emb


class CBraMod(nn.Module):
    def __init__(
        self,
        in_dim: int = 200,
        out_dim: int = 200,
        d_model: int = 200,
        dim_feedforward: int = 800,
        seq_len: int = 30,
        n_layer: int = 12,
        nhead: int = 8,
    ) -> None:
        super().__init__()
        self.patch_embedding = PatchEmbedding(in_dim, out_dim, d_model, seq_len)
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation=nn.GELU(),
            batch_first=True,
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=n_layer)
        self.proj_out = nn.Linear(d_model, out_dim)
        self.apply(_weights_init)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        embedding = self.patch_embedding(x, mask=mask)
        features = self.encoder(embedding)
        return self.proj_out(features)


def _weights_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv1d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
