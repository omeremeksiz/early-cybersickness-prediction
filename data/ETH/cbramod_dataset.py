# data/ETH/cbramod_dataset.py
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .cnn_dataset import EEGClsDataset


class CBraModETHPatchDataset(Dataset):
    """Wraps :class:`EEGClsDataset` to emit CBraMod-shaped windows."""

    def __init__(
        self,
        base_dataset: EEGClsDataset,
        *,
        patch_num: int = 30,
        patch_size: int = 200,
        resample_mode: str = "linear",
    ) -> None:
        super().__init__()
        self.base = base_dataset
        self.patch_num = int(patch_num)
        self.patch_size = int(patch_size)
        self.total_samples = self.patch_num * self.patch_size
        self.resample_mode = str(resample_mode)

        def _normalize(name: str) -> str:
            token = str(name).upper().strip()
            if token.startswith("EEG "):
                token = token[4:].strip()
            if " " in token:
                token = token.split()[-1]
            if "-" in token:
                token = token.split("-")[0]
            return token

        base_names = tuple(_normalize(n) for n in getattr(self.base, "channel_names", ()) if str(n).strip())
        if base_names:
            remap = getattr(self.base, "channel_remap", None)
            if remap is not None:
                idxs = remap.tolist() if hasattr(remap, "tolist") else list(remap)
                self.channel_names = tuple(base_names[i] for i in idxs)
            else:
                self.channel_names = base_names
        else:
            self.channel_names = tuple()

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        seq, label, pid = self.base[idx]  # seq: (W_in, C, T)
        if not torch.is_tensor(seq):
            seq = torch.tensor(seq, dtype=torch.float32)
        x = seq.float()
        w_in, channels, window_len = x.shape[0], x.shape[1], x.shape[2]
        x = x.permute(1, 0, 2).reshape(channels, w_in * window_len)

        total = x.shape[-1]
        if total != self.total_samples:
            align_corners = False if self.resample_mode in {"linear", "bilinear"} else None
            x = F.interpolate(
                x.unsqueeze(0),
                size=self.total_samples,
                mode=self.resample_mode,
                align_corners=align_corners,
            ).squeeze(0)

        x = x.view(channels, self.patch_num, self.patch_size)
        return x, label.float(), pid


def build_finetune_dataset(
    npz_path: str,
    *,
    input_windows: int,
    forecast_windows: int,
    gap_windows: int = 0,
    max_gap_windows: Optional[int] = None,
    max_input_windows: Optional[int] = None,
    max_forecast_windows: Optional[int] = None,
    task: str,
    level_tau: float = 0.40,
    stride: int = 1,
    channel_remap: Optional[Sequence[int]] = None,
    patch_num: int = 30,
    patch_size: int = 200,
) -> CBraModETHPatchDataset:
    base = EEGClsDataset(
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
    return CBraModETHPatchDataset(
        base,
        patch_num=patch_num,
        patch_size=patch_size,
    )
