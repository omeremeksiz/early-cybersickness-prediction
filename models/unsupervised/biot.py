# models/unsupervised/biot.py
from __future__ import annotations

import math

import torch
from torch import nn
try:
    from linear_attention_transformer import LinearAttentionTransformer
except ModuleNotFoundError as exc:  # pragma: no cover - informative guard
    raise ModuleNotFoundError(
        "BIOTEncoder requires the 'linear_attention_transformer' package. "
        "Install it with `pip install linear_attention_transformer`."
    ) from exc


class PatchFrequencyEmbedding(nn.Module):
    def __init__(self, emb_size: int = 256, n_freq: int = 101) -> None:
        super().__init__()
        self.projection = nn.Linear(n_freq, emb_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        return self.projection(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class BIOTEncoder(nn.Module):
    """Spectral tokenization + linear attention encoder used by BIOT."""

    def __init__(
        self,
        *,
        emb_size: int = 256,
        heads: int = 8,
        depth: int = 4,
        n_channels: int = 16,
        n_fft: int = 200,
        hop_length: int = 100,
        attn_layer_dropout: float = 0.2,
        attn_dropout: float = 0.2,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.patch_embedding = PatchFrequencyEmbedding(
            emb_size=emb_size,
            n_freq=self.n_fft // 2 + 1,
        )
        self.transformer = LinearAttentionTransformer(
            dim=emb_size,
            heads=heads,
            depth=depth,
            max_seq_len=max_seq_len,
            attn_layer_dropout=attn_layer_dropout,
            attn_dropout=attn_dropout,
        )
        self.positional_encoding = PositionalEncoding(emb_size)
        self.channel_tokens = nn.Embedding(n_channels, emb_size)
        self.index = nn.Parameter(torch.arange(n_channels), requires_grad=False)

    def stft(self, x: torch.Tensor) -> torch.Tensor:
        spectral = torch.stft(
            x.squeeze(1),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            center=False,
            onesided=True,
            return_complex=True,
        )
        return torch.abs(spectral)

    def forward(
        self,
        x: torch.Tensor,
        *,
        n_channel_offset: int = 0,
        perturb: bool = False,
    ) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected (batch, channels, time); received {tuple(x.shape)}")
        if x.size(1) > self.channel_tokens.num_embeddings:
            raise ValueError("Input channel count exceeds encoder channel token table.")

        embeddings = []
        for ch in range(x.size(1)):
            spec = self.stft(x[:, ch : ch + 1, :])
            token = self.patch_embedding(spec)
            channel_token = (
                self.channel_tokens(self.index[ch + n_channel_offset])
                .unsqueeze(0)
                .unsqueeze(0)
                .repeat(token.size(0), token.size(1), 1)
            )
            channel_emb = self.positional_encoding(token + channel_token)
            if perturb:
                length = channel_emb.size(1)
                new_len = torch.randint(length // 2, length + 1, (1,), device=channel_emb.device).item()
                perm = torch.randperm(length, device=channel_emb.device)[:new_len]
                channel_emb = channel_emb[:, perm]
            embeddings.append(channel_emb)

        sequence = torch.cat(embeddings, dim=1)
        encoded = self.transformer(sequence).mean(dim=1)
        return encoded
