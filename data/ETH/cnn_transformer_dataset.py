# data/ETH/cnn_transformer_dataset.py
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .cnn_dataset import EEGClsDataset


class CNNTransformerDataset(Dataset):
    """Wrap EEGClsDataset samples into a single waveform per channel for CNNTransformer."""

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
        target_length: int = 2000,
        resample_mode: str = "linear",
    ) -> None:
        super().__init__()
        self.base = EEGClsDataset(
            npz_path,
            input_windows=input_windows,
            forecast_windows=forecast_windows,
            gap_windows=gap_windows,
            max_gap_windows=max_gap_windows,
            max_input_windows=max_input_windows,
            max_forecast_windows=max_forecast_windows,
            task=task,
            level_tau=level_tau,
            stride=stride,
            channel_remap=channel_remap,
        )
        self.target_length = int(target_length)
        self.resample_mode = str(resample_mode)
        self.seq_labels = self.base.seq_labels
        self.valid_indices = self.base.valid_indices
        self.pids = self.base.pids
        self.channel_names = getattr(self.base, "channel_names", ())

    @property
    def groups(self):
        return self.base.groups

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        seq, label, pid = self.base[idx]  # seq: (W, C, T)
        if not torch.is_tensor(seq):
            seq = torch.tensor(seq, dtype=torch.float32)
        seq = seq.float()
        waveform = seq.permute(1, 0, 2).reshape(seq.shape[1], -1)  # (C, W*T)

        if self.target_length > 0 and waveform.shape[-1] != self.target_length:
            waveform = F.interpolate(
                waveform.unsqueeze(0),
                size=self.target_length,
                mode=self.resample_mode,
                align_corners=False
                if self.resample_mode in {"linear", "bilinear"}
                else None,
            ).squeeze(0)

        return waveform, label.float(), pid


def get_cnn_transformer_dataloader(
    npz_path: str,
    *,
    batch_size: int = 32,
    shuffle: bool = True,
    drop_last: bool = False,
    input_windows: int = 5,
    forecast_windows: int = 5,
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
    target_length: int = 2000,
    resample_mode: str = "linear",
) -> DataLoader:
    ds = CNNTransformerDataset(
        npz_path,
        input_windows=input_windows,
        forecast_windows=forecast_windows,
        gap_windows=gap_windows,
        max_gap_windows=max_gap_windows,
        max_input_windows=max_input_windows,
        max_forecast_windows=max_forecast_windows,
        task=task,
        level_tau=level_tau,
        stride=stride,
        channel_remap=channel_remap,
        target_length=target_length,
        resample_mode=resample_mode,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
