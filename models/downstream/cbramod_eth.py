# models/downstream/cbramod_eth.py
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import nn

from models.unsupervised import CBraMod


class CBraModFinetuneModel(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int = 200,
        out_dim: int = 200,
        d_model: int = 200,
        dim_feedforward: int = 800,
        seq_len: int = 30,
        n_layer: int = 12,
        nhead: int = 8,
        num_targets: int = 1,
        head_type: str = "avgpool",
        dropout: float = 0.1,
        head_hidden_dims: Optional[Sequence[int]] = None,
        pretrained_path: Optional[str] = None,
        freeze_backbone: bool = False,
        freeze_backbone_blocks: int = 0,
        map_location: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.backbone = CBraMod(
            in_dim=in_dim,
            out_dim=out_dim,
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            seq_len=seq_len,
            n_layer=n_layer,
            nhead=nhead,
        )

        if pretrained_path:
            from utils.checkpoints import load_clean_state_dict

            state = load_clean_state_dict(pretrained_path, map_location=map_location or "cpu")
            self.backbone.load_state_dict(state, strict=True)

        # Ensure all backbone parameters land in float32 even if the checkpoint was saved in half precision.
        self.backbone.float()
        self.backbone.proj_out = nn.Identity()
        self._maybe_freeze_backbone(freeze_backbone, freeze_backbone_blocks)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        head_type = head_type.lower()
        hidden = d_model
        head_dropout = float(dropout)

        if head_type == "avgpool":
            self.head = nn.Sequential(
                GlobalAvgPool(),
                nn.Dropout(head_dropout),
                nn.Linear(d_model, num_targets),
            )
        elif head_type == "mlp":
            dims = list(head_hidden_dims) if head_hidden_dims else [d_model]
            layers = [GlobalAvgPool()]
            in_dim = d_model
            for dim in dims:
                dim = int(dim)
                layers.append(nn.Linear(in_dim, dim))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(head_dropout))
                in_dim = dim
            layers.append(nn.Linear(in_dim, num_targets))
            self.head = nn.Sequential(*layers)
        elif head_type == "flatten":
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.LazyLinear(d_model),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(d_model, num_targets),
            )
        elif head_type == "patch_mlp":
            self.head = self._build_patch_mlp_head(head_dropout, num_targets, head_hidden_dims)
        else:
            raise ValueError(f"Unknown head_type '{head_type}'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)  # (B, C, S, D)
        return self.head(feats)

    def _maybe_freeze_backbone(self, freeze_all: bool, freeze_blocks: int) -> None:
        if freeze_all or freeze_blocks <= 0:
            return
        modules = []
        modules.append(self.backbone.patch_embedding)
        layers = getattr(self.backbone.encoder, "layers", None)
        if layers is not None:
            freeze_count = min(int(freeze_blocks), len(layers))
            modules.extend(layers[:freeze_count])
        for module in modules:
            for param in module.parameters():
                param.requires_grad = False

    def _build_patch_mlp_head(
        self,
        dropout: float,
        num_targets: int,
        hidden_dims: Optional[Sequence[int]],
    ) -> nn.Sequential:
        layers = [nn.Flatten()]
        dims = list(hidden_dims) if hidden_dims is not None else [800, 200]
        if not dims:
            layers.append(nn.LazyLinear(num_targets))
            return nn.Sequential(*layers)

        for dim in dims:
            layers.append(nn.LazyLinear(int(dim)))
            layers.append(nn.ELU())
            layers.append(nn.Dropout(dropout))

        layers.append(nn.LazyLinear(num_targets))
        return nn.Sequential(*layers)



class GlobalAvgPool(nn.Module):
    """Mean reduction over channel and temporal dimensions."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, S, D) -> average over C and S
        return x.mean(dim=(1, 2))
