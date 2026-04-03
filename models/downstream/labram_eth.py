# models/downstream/labram_eth.py
from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

from models.unsupervised.labram import NeuralTransformer
from data.ETH.labram_dataset import map_labram_channels_to_indices


class LaBraMFinetuneModel(nn.Module):
    def __init__(
        self,
        *,
        patch_num: int = 15,
        patch_size: int = 200,
        num_targets: int = 1,
        channel_names: Optional[Sequence[str]] = None,
        freeze_backbone: bool = False,
        freeze_backbone_blocks: int = 0,
        head_type: str = "cls",
        head_dropout: float = 0.1,
        head_hidden_dims: Optional[Sequence[int]] = None,
        pretrained_path: Optional[str] = None,
        map_location: str = "cpu",
        model_key: str = "model|module",
        filter_prefix: str = "student.",
        load_prefix: str = "",
        backbone: Optional[dict] = None,
    ) -> None:
        super().__init__()
        backbone = dict(backbone or {})
        embed_dim = int(backbone.get("embed_dim", 200))
        depth = int(backbone.get("depth", 12))
        num_heads = int(backbone.get("num_heads", 10))
        out_chans = int(backbone.get("out_chans", 8))
        mlp_ratio = float(backbone.get("mlp_ratio", 4.0))
        qkv_bias = bool(backbone.get("qkv_bias", True))
        drop_rate = float(backbone.get("drop_rate", 0.0))
        attn_drop_rate = float(backbone.get("attn_drop_rate", 0.0))
        drop_path_rate = float(backbone.get("drop_path_rate", 0.0))
        init_values = backbone.get("init_values")
        init_values = float(init_values) if init_values is not None else None
        use_abs_pos_emb = bool(backbone.get("use_abs_pos_emb", False))
        use_mean_pooling = bool(backbone.get("use_mean_pooling", True))
        init_scale = float(backbone.get("init_scale", 0.001))
        eeg_size = int(backbone.get("eeg_size", patch_num * patch_size))
        if eeg_size != patch_num * patch_size:
            eeg_size = patch_num * patch_size

        use_qk_norm = backbone.get("use_qk_norm", True)
        qk_norm = None
        if use_qk_norm:
            qk_norm = lambda dim: nn.LayerNorm(dim, eps=1e-6)

        self.patch_num = int(patch_num)
        self.patch_size = int(patch_size)
        head_type = str(head_type).lower()

        self.backbone = NeuralTransformer(
            eeg_size=eeg_size,
            patch_size=self.patch_size,
            in_chans=int(backbone.get("in_chans", 1)),
            out_chans=out_chans,
            num_classes=int(num_targets),
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            init_values=init_values,
            use_abs_pos_emb=use_abs_pos_emb,
            use_mean_pooling=use_mean_pooling,
            init_scale=init_scale,
        )

        self.custom_head: Optional[nn.Module] = None
        if head_type == "mlp":
            self.backbone.head = nn.Identity()
            dims = list(head_hidden_dims) if head_hidden_dims else [embed_dim]
            layers: list[nn.Module] = []
            in_dim = embed_dim
            dropout = float(head_dropout)
            for dim in dims:
                dim = int(dim)
                layers.append(nn.Linear(in_dim, dim))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
                in_dim = dim
            layers.append(nn.Linear(in_dim, int(num_targets)))
            self.custom_head = nn.Sequential(*layers)
        elif head_type != "cls":
            raise ValueError(f"Unsupported head_type '{head_type}'")

        self.input_indices = map_labram_channels_to_indices(channel_names or ())

        if pretrained_path:
            self._load_pretrained(
                pretrained_path,
                map_location=map_location,
                model_key=model_key,
                filter_prefix=filter_prefix,
                load_prefix=load_prefix,
        )

        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if name.startswith("head."):
                    param.requires_grad = True
                else:
                    param.requires_grad = False
        else:
            freeze_blocks = int(freeze_backbone_blocks or 0)
            if freeze_blocks > 0:
                self._freeze_lower_blocks(freeze_blocks)

    def _load_pretrained(
        self,
        path: str,
        *,
        map_location: str,
        model_key: str,
        filter_prefix: str,
        load_prefix: str,
    ) -> None:
        with torch.serialization.safe_globals([np.core.multiarray.scalar]):
            checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        checkpoint_model = None
        if isinstance(checkpoint, dict):
            for key in model_key.split("|"):
                if key and key in checkpoint:
                    checkpoint_model = checkpoint[key]
                    break
        if checkpoint_model is None:
            checkpoint_model = checkpoint

        if isinstance(checkpoint_model, dict) and filter_prefix:
            filtered = OrderedDict()
            prefix = filter_prefix
            for key, value in checkpoint_model.items():
                if key.startswith(prefix):
                    filtered[key[len(prefix) :]] = value
            if filtered:
                checkpoint_model = filtered

        if not isinstance(checkpoint_model, dict):
            raise TypeError(f"Unsupported checkpoint format at {path}")

        state_dict = self.backbone.state_dict()
        for key in ("head.weight", "head.bias"):
            if key in checkpoint_model and checkpoint_model[key].shape != state_dict[key].shape:
                checkpoint_model.pop(key)

        keys_to_drop = [k for k in checkpoint_model if "relative_position_index" in k]
        for key in keys_to_drop:
            checkpoint_model.pop(key)

        load_kwargs = {"strict": False}
        if load_prefix:
            load_kwargs["strict"] = False
            new_dict = OrderedDict()
            for key, value in checkpoint_model.items():
                if key.startswith(load_prefix):
                    new_dict[key[len(load_prefix) :]] = value
            if new_dict:
                checkpoint_model = new_dict

        missing, unexpected = self.backbone.load_state_dict(checkpoint_model, **load_kwargs)
        if missing:
            print(f"[LaBraM] Missing keys when loading pretrained weights: {sorted(missing)}")
        if unexpected:
            print(f"[LaBraM] Unexpected keys when loading pretrained weights: {sorted(unexpected)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if x.dim() != 4:
            raise ValueError(f"Expected input shape (B, C, P, T); got {tuple(x.shape)}")
        if self.custom_head is None:
            return self.backbone(x, input_chans=self.input_indices)
        tokens = self.backbone.forward_features(
            x,
            input_chans=self.input_indices,
            return_patch_tokens=True,
            return_all_tokens=False,
        )
        pooled = tokens.mean(dim=1)
        return self.custom_head(pooled)

    def no_weight_decay(self) -> set[str]:
        skip = set()
        if hasattr(self.backbone, "no_weight_decay"):
            skip.update(self.backbone.no_weight_decay())
        return skip

    def _freeze_lower_blocks(self, count: int) -> None:
        num_blocks = len(self.backbone.blocks)
        count = max(0, min(int(count), num_blocks))
        if count == 0:
            return
        modules = [self.backbone.patch_embed]
        for block in self.backbone.blocks[:count]:
            modules.append(block)
        for module in modules:
            for param in module.parameters():
                param.requires_grad = False
