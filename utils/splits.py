# utils/splits.py
from __future__ import annotations

import numpy as np


def tail_validation_split(
    train_indices: np.ndarray,
    groups: np.ndarray,
    *,
    val_ratio: float = 0.1,
    min_val_per_subject: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    train_indices = np.asarray(train_indices, dtype=int)
    if train_indices.size == 0 or val_ratio <= 0:
        return train_indices, np.array([], dtype=int)

    val_indices = []
    keep_indices = []
    train_groups = groups[train_indices]

    for pid in np.unique(train_groups):
        pid_mask = train_groups == pid
        pid_indices = np.sort(train_indices[pid_mask])
        if pid_indices.size <= 1:
            keep_indices.append(pid_indices)
            continue

        desired = max(min_val_per_subject, int(np.ceil(pid_indices.size * val_ratio)))
        val_count = min(pid_indices.size - 1, desired)
        if val_count <= 0:
            keep_indices.append(pid_indices)
            continue

        val_indices.append(pid_indices[-val_count:])
        keep_indices.append(pid_indices[:-val_count])

    train_split = np.concatenate(keep_indices) if keep_indices else np.array([], dtype=int)
    val_split = np.concatenate(val_indices) if val_indices else np.array([], dtype=int)
    return train_split, val_split
