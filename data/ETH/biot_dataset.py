# data/ETH/biot_dataset.py
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .cnn_dataset import EEGClsDataset


def _normalize_name(name: str) -> str:
    token = str(name).upper().strip()
    if token.startswith("EEG "):
        token = token[4:].strip()
    if token.endswith("-REF"):
        token = token[:-4].strip()
    if token.endswith("-LE"):
        token = token[:-3].strip()
    return token.replace(" ", "")


CHANNEL_FALLBACKS = {
    "T7": ("T3",),
    "T8": ("T4",),
    "P7": ("T5",),
    "P8": ("T6",),
}

DEFAULT_BIOT_PAIRS_16 = (
    ("FP1", "F7"),
    ("F7", "T7"),
    ("T7", "P7"),
    ("P7", "O1"),
    ("FP2", "F8"),
    ("F8", "T8"),
    ("T8", "P8"),
    ("P8", "O2"),
    ("FP1", "F3"),
    ("F3", "C3"),
    ("C3", "P3"),
    ("P3", "O1"),
    ("FP2", "F4"),
    ("F4", "C4"),
    ("C4", "P4"),
    ("P4", "O2"),
)

DEFAULT_BIOT_PAIRS_18 = DEFAULT_BIOT_PAIRS_16 + (("C3", "A2"), ("C4", "A1"))


def _build_lookup(names: Sequence[str]) -> dict[str, int]:
    lookup = {}
    for idx, name in enumerate(names):
        key = _normalize_name(name)
        if key not in lookup:
            lookup[key] = idx
    return lookup


def _resolve_index(
    lookup: dict[str, int],
    target: str,
) -> int:
    norm = _normalize_name(target)
    if norm in lookup:
        return lookup[norm]
    for fallback in CHANNEL_FALLBACKS.get(norm, ()):
        fb_norm = _normalize_name(fallback)
        if fb_norm in lookup:
            return lookup[fb_norm]
    raise KeyError(f"Channel '{target}' (normalized '{norm}') not found in dataset.")


class BIOTETHDataset(Dataset):
    """Wrap EEGClsDataset samples into BIOT-ready bipolar montages."""

    def __init__(
        self,
        base_dataset: EEGClsDataset,
        *,
        channel_pairs: Optional[Sequence[Sequence[str]]] = None,
        target_length: int = 2000,
        resample_mode: str = "linear",
        use_18_channels: bool = False,
        bipolar: bool = True,
    ) -> None:
        super().__init__()
        self.base = base_dataset
        self.bipolar = bool(bipolar)
        if channel_pairs is None:
            channel_pairs = DEFAULT_BIOT_PAIRS_18 if use_18_channels else DEFAULT_BIOT_PAIRS_16
        self.channel_pairs: Tuple[Tuple[str, str], ...] = tuple((str(a), str(b)) for a, b in channel_pairs)
        self.bipolar_names = tuple(f"{a}-{b}" for a, b in self.channel_pairs)
        self.target_length = int(target_length)
        self.resample_mode = str(resample_mode)

        raw_names: Sequence[str] = getattr(self.base, "channel_names", ())
        if not raw_names:
            raise ValueError("Underlying dataset must expose channel_names for BIOT pairing.")
        remap = getattr(self.base, "channel_remap", None)
        if remap is not None:
            idxs = remap.tolist() if hasattr(remap, "tolist") else list(remap)
            raw_names = [raw_names[i] for i in idxs]
        self.channel_names = tuple(_normalize_name(name) for name in raw_names)
        self.lookup = _build_lookup(self.channel_names)
        self.n_channels = len(self.channel_pairs) if self.bipolar else len(self.channel_names)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        seq, label, pid = self.base[idx]  # seq: (W, C, T)
        if not torch.is_tensor(seq):
            seq = torch.tensor(seq, dtype=torch.float32)
        seq = seq.float()
        # Merge context windows into a single waveform per channel
        waveform = seq.permute(1, 0, 2).reshape(seq.shape[1], -1)  # (C, W*T)

        if self.bipolar:
            bipolar = []
            for pos, neg in self.channel_pairs:
                pos_idx = _resolve_index(self.lookup, pos)
                neg_idx = _resolve_index(self.lookup, neg)
                bipolar.append(waveform[pos_idx] - waveform[neg_idx])
            x = torch.stack(bipolar, dim=0)
        else:
            x = waveform

        if self.target_length > 0 and x.shape[-1] != self.target_length:
            x = F.interpolate(
                x.unsqueeze(0),
                size=self.target_length,
                mode=self.resample_mode,
                align_corners=False if self.resample_mode in {"linear", "bilinear"} else None,
            ).squeeze(0)

        return x, label.float(), pid


def build_biot_finetune_dataset(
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
    channel_pairs: Optional[Sequence[Sequence[str]]] = None,
    target_length: int = 2000,
    resample_mode: str = "linear",
    use_18_channels: bool = False,
    bipolar: bool = True,
) -> BIOTETHDataset:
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
    return BIOTETHDataset(
        base,
        channel_pairs=channel_pairs,
        target_length=target_length,
        resample_mode=resample_mode,
        use_18_channels=use_18_channels,
        bipolar=bipolar,
    )
