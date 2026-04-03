# data/ETH/cnn_dataset.py
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class EEGClsDataset(Dataset):
    def __init__(
        self,
        npz_path: str,
        *,
        input_windows: int,
        forecast_windows: int,
        gap_windows: int = 0,
        max_gap_windows: Optional[int] = None,
        max_input_windows: Optional[int] = None,
        max_forecast_windows: Optional[int] = None,
        task: str = "forecasting",
        level_tau: float = 0.40,
        stride: int = 1,
        channel_remap: Optional[Sequence[int]] = None,
    ) -> None:
        bundle = np.load(npz_path, allow_pickle=True)
        self.eeg = torch.tensor(bundle["eeg_windows"], dtype=torch.float32)  # (N, C, T)
        self.lbl = torch.tensor(bundle["cs_labels"], dtype=torch.float32)  # (N,)
        self.pids = np.asarray(bundle["participant_ids"])
        self.group_vec = np.asarray(bundle.get("session_ids", self.pids))
        self.channel_names = tuple(bundle.get("channel_names", []))

        self.W_in = int(input_windows)
        self.W_out = int(forecast_windows)
        self.W_gap = int(gap_windows)
        if self.W_in <= 0:
            raise ValueError("input_windows must be positive.")
        if self.W_out <= 0:
            raise ValueError("forecast_windows must be positive.")
        if self.W_gap < 0:
            raise ValueError("gap_windows cannot be negative.")
        if max_gap_windows is None:
            self.max_gap_windows = self.W_gap
        else:
            self.max_gap_windows = int(max_gap_windows)
        if self.max_gap_windows < 0:
            raise ValueError("max_gap_windows cannot be negative.")
        # Use the larger of gap_windows and max_gap_windows for both indexing and label horizons.
        self.index_gap = max(self.W_gap, self.max_gap_windows)
        self.label_gap = self.index_gap
        self.task = str(task)
        if self.task not in {"detection", "forecasting"}:
            raise ValueError("task must be 'detection' or 'forecasting'.")

        self.tau = float(level_tau)
        self.stride = max(1, int(stride))

        # Optional fixed-span mode: anchors shared across different input/forecast lengths.
        self.use_fixed_span = max_input_windows is not None or max_forecast_windows is not None
        if self.use_fixed_span:
            self.max_input = int(max_input_windows) if max_input_windows is not None else self.W_in
            self.max_forecast = int(max_forecast_windows) if max_forecast_windows is not None else self.W_out
            if self.W_in > self.max_input:
                raise ValueError("input_windows cannot exceed max_input_windows.")
            if self.W_out > self.max_forecast:
                raise ValueError("forecast_windows cannot exceed max_forecast_windows.")
            self.total_span = self.max_input + self.label_gap + self.max_forecast
        else:
            self.max_input = self.W_in
            self.max_forecast = self.W_out
            self.total_span = self.W_in + self.label_gap + self.W_out

        if channel_remap is not None:
            remap = torch.tensor(list(channel_remap), dtype=torch.long)
            if remap.dim() != 1 or remap.numel() == 0:
                raise ValueError("channel_remap must be a 1D sequence with at least one index.")
            self.channel_remap = remap
        else:
            self.channel_remap = None

        self.event_mask = (self.lbl >= self.tau)
        self.valid_indices, self.seq_labels = self._compute_valid_indices_and_labels()

    @property
    def groups(self) -> np.ndarray:
        return self.group_vec[self.valid_indices]

    def _segments_by_group(self) -> Sequence[Tuple[int, int]]:
        segs = []
        g = self.group_vec
        n = len(g)
        if n == 0:
            return segs
        start = 0
        for i in range(1, n):
            if g[i] != g[i - 1]:
                segs.append((start, i))
                start = i
        segs.append((start, n))
        return segs

    def _compute_valid_indices_and_labels(self):
        idxs, ys = [], []
        sample_span = self.total_span

        for a, b in self._segments_by_group():
            L = b - a
            if L < sample_span:
                continue

            last_start = b - sample_span
            s = a
            while s <= last_start:
                span_start = s
                if self.use_fixed_span:
                    horizon_start = span_start + self.max_input + self.label_gap
                else:
                    horizon_start = span_start + self.W_in + self.label_gap
                horizon_end = horizon_start + self.W_out
                label = float(self.event_mask[horizon_start:horizon_end].max().item())
                idxs.append(s)
                ys.append(label)
                s += self.stride

        return np.asarray(idxs, dtype=np.int64), torch.tensor(ys, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return int(len(self.valid_indices))

    def __getitem__(self, index: int):
        span_start = int(self.valid_indices[index])
        if self.use_fixed_span:
            horizon_start = span_start + self.max_input + self.label_gap
        else:
            horizon_start = span_start + self.W_in + self.label_gap
        horizon_end = horizon_start + self.W_out
        input_end = horizon_start - self.label_gap
        input_start = input_end - self.W_in
        if self.task == "forecasting":
            window = self.eeg[input_start:input_end]
        else:
            window = self.eeg[horizon_start:horizon_end]
        if self.channel_remap is not None:
            window = window[:, self.channel_remap]
        label = self.seq_labels[index]
        pid = self.pids[span_start]
        return window, label, pid


def get_cnn_dataloader(
    npz_path: str,
    *,
    batch_size: int = 32,
    shuffle: bool = True,
    drop_last: bool = False,
    input_windows: int = 5,
    pred_windows: int = 5,
    gap_windows: int = 0,
    max_gap_windows: Optional[int] = None,
    max_input_windows: Optional[int] = None,
    max_forecast_windows: Optional[int] = None,
    task: str = "forecasting",
    level_tau: float = 0.20,
    stride: int = 1,
    num_workers: int = 0,
    pin_memory: bool = False,
    channel_remap: Optional[Sequence[int]] = None,
) -> DataLoader:
    ds = EEGClsDataset(
        npz_path,
        input_windows=input_windows,
        forecast_windows=pred_windows,
        gap_windows=gap_windows,
        max_gap_windows=max_gap_windows,
        max_input_windows=max_input_windows,
        max_forecast_windows=max_forecast_windows,
        task=task,
        level_tau=level_tau,
        stride=stride,
        channel_remap=channel_remap,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
