# utils/layer_decay.py
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import json
import torch


def _strip_prefix(name: str) -> str:
    if name.startswith("model."):
        name = name[len("model.") :]
    if name.startswith("backbone."):
        name = name[len("backbone.") :]
    return name


def _num_layer_for_vit(var_name: str, max_layer: int) -> int:
    if var_name in {"cls_token", "mask_token", "pos_embed"}:
        return 0
    if var_name.startswith("patch_embed"):
        return 0
    if var_name.startswith("rel_pos_bias"):
        return max_layer - 1
    if var_name.startswith("blocks"):
        layer_id = int(var_name.split(".")[1])
        return layer_id + 1
    return max_layer - 1


class LayerDecayValueAssigner:
    def __init__(self, values: Sequence[float]) -> None:
        self.values = list(values)

    def get_scale(self, layer_id: int) -> float:
        return self.values[layer_id]

    def get_layer_id(self, var_name: str) -> int:
        stripped = _strip_prefix(var_name)
        return _num_layer_for_vit(stripped, len(self.values))


def build_layer_decay_optimizer_groups(
    module: torch.nn.Module,
    *,
    weight_decay: float,
    skip_list: Iterable[str],
    assigner: LayerDecayValueAssigner,
    filter_names: Sequence[str] | None = None,
) -> List[Dict]:
    skip = set(skip_list or [])
    filter_names = tuple(filter_names or [])
    param_group_names: Dict[str, Dict] = {}
    param_group_vars: Dict[str, Dict] = {}

    def _should_filter(name: str) -> bool:
        return any(token in name for token in filter_names)

    def _in_skip(name: str) -> bool:
        stripped = _strip_prefix(name)
        return stripped in skip or name in skip

    for name, param in module.named_parameters():
        if not param.requires_grad or _should_filter(name):
            continue

        stripped = _strip_prefix(name)
        if param.ndim <= 1 or name.endswith(".bias") or _in_skip(name):
            group_name = "no_decay"
            this_weight_decay = 0.0
        else:
            group_name = "decay"
            this_weight_decay = weight_decay

        layer_id = assigner.get_layer_id(stripped)
        group_name = f"layer_{layer_id}_{group_name}"
        if group_name not in param_group_vars:
            scale = assigner.get_scale(layer_id)
            param_group_vars[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale,
            }
            param_group_names[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale,
            }

        param_group_vars[group_name]["params"].append(param)
        param_group_names[group_name]["params"].append(name)

    print("Layer-wise param groups:", json.dumps(param_group_names, indent=2))
    return list(param_group_vars.values())
