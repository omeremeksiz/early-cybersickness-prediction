# data/ETH/labram_dataset.py
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .cnn_dataset import EEGClsDataset


STANDARD_1020: Sequence[str] = (
    "FP1",
    "FPZ",
    "FP2",
    "AF9",
    "AF7",
    "AF5",
    "AF3",
    "AF1",
    "AFZ",
    "AF2",
    "AF4",
    "AF6",
    "AF8",
    "AF10",
    "F9",
    "F7",
    "F5",
    "F3",
    "F1",
    "FZ",
    "F2",
    "F4",
    "F6",
    "F8",
    "F10",
    "FT9",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "FT10",
    "T9",
    "T7",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "T8",
    "T10",
    "TP9",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "TP10",
    "P9",
    "P7",
    "P5",
    "P3",
    "P1",
    "PZ",
    "P2",
    "P4",
    "P6",
    "P8",
    "P10",
    "PO9",
    "PO7",
    "PO5",
    "PO3",
    "PO1",
    "POZ",
    "PO2",
    "PO4",
    "PO6",
    "PO8",
    "PO10",
    "O1",
    "OZ",
    "O2",
    "O9",
    "CB1",
    "CB2",
    "IZ",
    "O10",
    "T3",
    "T5",
    "T4",
    "T6",
    "M1",
    "M2",
    "A1",
    "A2",
    "CFC1",
    "CFC2",
    "CFC3",
    "CFC4",
    "CFC5",
    "CFC6",
    "CFC7",
    "CFC8",
    "CCP1",
    "CCP2",
    "CCP3",
    "CCP4",
    "CCP5",
    "CCP6",
    "CCP7",
    "CCP8",
    "T1",
    "T2",
    "FTT9H",
    "TTP7H",
    "TPP9H",
    "FTT10H",
    "TPP8H",
    "TPP10H",
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
)


def _normalize_channel_name(name: str) -> str:
    token = str(name).upper().strip()
    if token.startswith("EEG "):
        token = token[4:].strip()
    if " " in token:
        token = token.split()[-1]
    if "-" in token:
        token = token.split("-")[0]
    return token


def map_labram_channels_to_indices(names: Sequence[str]) -> Sequence[int]:
    """Convert dataset channel order into LaBraM positional indices."""
    if not names:
        return ()
    indices = [0]
    missing = []
    for raw in names:
        normalized = _normalize_channel_name(raw)
        try:
            indices.append(STANDARD_1020.index(normalized) + 1)
        except ValueError:
            missing.append(raw)
    if missing:
        raise ValueError(
            "Unrecognized channel names for LaBraM positional embeddings: "
            f"{', '.join(sorted(set(missing)))}"
        )
    return tuple(indices)


class LaBraMETHPatchDataset(Dataset):
    """Wraps :class:`EEGClsDataset` to emit LaBraM-shaped windows with channel metadata."""

    def __init__(
        self,
        base_dataset: EEGClsDataset,
        *,
        patch_num: int = 15,
        patch_size: int = 200,
        resample_mode: str = "linear",
    ) -> None:
        super().__init__()
        self.base = base_dataset
        self.patch_num = int(patch_num)
        self.patch_size = int(patch_size)
        self.total_samples = self.patch_num * self.patch_size
        self.resample_mode = str(resample_mode)
        remap = getattr(self.base, "channel_remap", None)

        base_names_raw = tuple(n for n in getattr(self.base, "channel_names", ()) if str(n).strip())
        if base_names_raw:
            normalized = tuple(_normalize_channel_name(name) for name in base_names_raw)
            if remap is not None:
                idxs = remap.tolist() if hasattr(remap, "tolist") else list(remap)
                selected = tuple(normalized[i] for i in idxs)
            else:
                selected = normalized

            if selected and all(name.startswith("CH") for name in selected):
                canonical = (
                    "FP1",
                    "FP2",
                    "F7",
                    "F3",
                    "FZ",
                    "F4",
                    "F8",
                    "T3",
                    "C3",
                    "CZ",
                    "C4",
                    "T4",
                    "T5",
                    "P3",
                    "PZ",
                    "P4",
                    "T6",
                    "O1",
                    "O2",
                )
                if len(selected) != len(canonical):
                    raise ValueError(
                        "Channel placeholders detected but canonical LaBraM mapping "
                        "does not match channel count."
                    )
                selected = canonical

            self.channel_names = selected
        elif remap is not None:
            # No original names; synthesize placeholders that align with the 10-20 ordering.
            # The expected order after applying channel_remap is provided by STANDARD_1020.
            expected = int(remap.numel())
            candidate = (
                "FP1",
                "FP2",
                "F7",
                "F3",
                "FZ",
                "F4",
                "F8",
                "T3",
                "C3",
                "CZ",
                "C4",
                "T4",
                "T5",
                "P3",
                "PZ",
                "P4",
                "T6",
                "O1",
                "O2",
            )
            if expected != len(candidate):
                raise ValueError(
                    "Missing channel names in dataset and override; unable to infer LaBraM ordering."
                )
            self.channel_names = candidate
        else:
            # No channel information available.
            raise ValueError(
                "Dataset does not provide channel names and no override was given; cannot build LaBraM dataset."
            )
        self.positional_indices = map_labram_channels_to_indices(self.channel_names)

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


def build_labram_finetune_dataset(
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
    patch_num: int = 15,
    patch_size: int = 200,
) -> LaBraMETHPatchDataset:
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
    return LaBraMETHPatchDataset(
        base,
        patch_num=patch_num,
        patch_size=patch_size,
    )
