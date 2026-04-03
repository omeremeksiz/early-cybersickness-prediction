# models/downstream/biot_eth.py
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import nn

from models.unsupervised import BIOTEncoder


class BIOTFinetuneModel(nn.Module):
    def __init__(
        self,
        *,
        n_channels: int = 16,
        emb_size: int = 256,
        heads: int = 8,
        depth: int = 4,
        n_fft: int = 200,
        hop_length: int = 100,
        num_targets: int = 1,
        head_type: str = "linear",
        head_hidden_dims: Optional[Sequence[int]] = None,
        dropout: float = 0.1,
        pretrained_path: Optional[str] = None,
        map_location: str = "cpu",
        freeze_backbone: bool = False,
        freeze_backbone_blocks: int = 0,
        attn_layer_dropout: float = 0.2,
        attn_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = BIOTEncoder(
            emb_size=emb_size,
            heads=heads,
            depth=depth,
            n_channels=n_channels,
            n_fft=n_fft,
            hop_length=hop_length,
            attn_layer_dropout=attn_layer_dropout,
            attn_dropout=attn_dropout,
        )
        if pretrained_path:
            self._load_pretrained(pretrained_path, map_location=map_location)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        elif freeze_backbone_blocks > 0:
            self._freeze_lower_blocks(freeze_backbone_blocks)

        head_type = str(head_type).lower()
        layers: list[nn.Module] = [nn.Dropout(float(dropout))]
        if head_type == "linear":
            layers.append(nn.Linear(emb_size, num_targets))
        elif head_type == "mlp":
            dims = list(head_hidden_dims or [emb_size])
            in_dim = emb_size
            for dim in dims:
                layers.append(nn.Linear(in_dim, int(dim)))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(float(dropout)))
                in_dim = int(dim)
            layers.append(nn.Linear(in_dim, num_targets))
        else:
            raise ValueError(f"Unsupported head_type '{head_type}'.")
        self.head = nn.Sequential(*layers)

    def _load_pretrained(self, path: str, *, map_location: str) -> None:
        state = torch.load(path, map_location=map_location, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise TypeError(f"Unsupported checkpoint format at {path}")

        key = "channel_tokens.weight"
        if key in state:
            target = self.backbone.channel_tokens.weight
            src = state[key]
            if src.shape[0] != target.shape[0]:
                new_weight = target.detach().clone()
                count = min(src.shape[0], target.shape[0])
                new_weight[:count] = src[:count]
                state[key] = new_weight
        idx_key = "index"
        if idx_key in state and state[idx_key].shape != self.backbone.index.shape:
            state.pop(idx_key)
        self.backbone.load_state_dict(state, strict=False)

    def _freeze_lower_blocks(self, count: int) -> None:
        layers = getattr(self.backbone.transformer, "layers", None)
        if not layers:
            return
        count = max(0, min(int(count), len(layers)))
        frozen = list(layers[:count])
        for module in frozen:
            for param in module.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)
