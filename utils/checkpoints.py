# utils/checkpoints.py
from __future__ import annotations

from typing import Dict, Mapping, MutableMapping

import torch


def load_clean_state_dict(path: str, map_location: str = "cpu") -> Dict[str, torch.Tensor]:
    """Load a model checkpoint, removing common Lightning/DDP prefixes."""

    state = torch.load(path, map_location=map_location)
    if isinstance(state, MutableMapping) and "state_dict" in state:
        state = state["state_dict"]

    cleaned = {}
    if isinstance(state, Mapping):
        for key, value in state.items():
            if key.startswith("module.model."):
                cleaned[key[len("module.model.") :]] = value
            elif key.startswith("module."):
                cleaned[key[len("module.") :]] = value
            elif key.startswith("model."):
                cleaned[key[len("model.") :]] = value
            else:
                cleaned[key] = value
    else:
        raise TypeError(f"Unsupported checkpoint format type: {type(state)}")

    # CBraMod compatibility: older checkpoints stored proj_out as Sequential
    if "proj_out.0.weight" in cleaned and "proj_out.weight" not in cleaned:
        cleaned["proj_out.weight"] = cleaned.pop("proj_out.0.weight")
    if "proj_out.0.bias" in cleaned and "proj_out.bias" not in cleaned:
        cleaned["proj_out.bias"] = cleaned.pop("proj_out.0.bias")

    return cleaned
