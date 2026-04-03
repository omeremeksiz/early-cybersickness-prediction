# data/ETH/preprocessing_eth.py
"""
    - ``eeg_windows``: (N, C, T) float32 array (default 24 channels × 600 samples)
    - ``cs_labels``: (N,) float32 smoothed continuous labels in [0, 1]
    - ``participant_ids``: (N,) object array with participant identifiers
    - ``session_ids``: (N,) object array with participant/session prefixes
    - ``channel_names``: (C,) object array listing channel order in the NPZ
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, resample_poly

CHANNEL_NAME_MAP = {
    "ch_1": "EEG P3-REF",
    "ch_2": "EEG C3-REF",
    "ch_3": "EEG F3-REF",
    "ch_4": "EEG FZ-REF",
    "ch_5": "EEG F4-REF",
    "ch_6": "EEG C4-REF",
    "ch_7": "EEG P4-REF",
    "ch_8": "EEG CZ-REF",
    "ch_9": "EEG PZ-REF",
    "ch_10": "EEG A1-REF",
    "ch_11": "EEG FP1-REF",
    "ch_12": "EEG FP2-REF",
    "ch_13": "EEG T3-REF",
    "ch_14": "EEG T5-REF",
    "ch_15": "EEG O1-REF",
    "ch_16": "EEG O2-REF",
    "ch_17": "EEG X3-REF",
    "ch_18": "EEG X2-REF",
    "ch_19": "EEG F7-REF",
    "ch_20": "EEG F8-REF",
    "ch_21": "EEG X1-REF",
    "ch_22": "EEG A2-REF",
    "ch_23": "EEG T6-REF",
    "ch_24": "EEG T4-REF",
}

# signal utilities
def preprocess_eeg(
    eeg_data: np.ndarray,
    *,
    orig_fs: int = 300,
    target_fs: int = 200,
    bp_lower: float = 0.3,
    bp_upper: float = 75.0,
    notch_freq: float = 60.0,
    notch_q: float = 30.0,
    normalize: bool = False,
) -> np.ndarray:
    """Resample, band-pass, notch-filter, and scale an EEG window."""
    seg = resample_poly(eeg_data, up=target_fs, down=orig_fs, axis=0)
    nyq = target_fs / 2.0
    b_bp, a_bp = butter(4, [bp_lower / nyq, bp_upper / nyq], btype="band")
    seg = filtfilt(b_bp, a_bp, seg, axis=0)
    w0 = notch_freq / nyq
    b_notch, a_notch = iirnotch(w0, notch_q)
    seg = filtfilt(b_notch, a_notch, seg, axis=0)
    seg = seg.astype(np.float32, copy=False)
    if normalize:
        mean = np.mean(seg, axis=0, keepdims=True)
        std = np.std(seg, axis=0, keepdims=True) + 1e-8
        seg = (seg - mean) / std
    seg /= 100.0
    return seg


def _read_excel(path: str) -> pd.DataFrame:
    try:
        return pd.read_excel(path, engine="openpyxl")
    except Exception:
        return pd.read_excel(path)


def discover_pairs(participant_path: str) -> List[Tuple[str, str, str]]:
    eeg_files = [f for f in os.listdir(participant_path) if f.endswith("_EEG.xlsx")]
    cs_files = [f for f in os.listdir(participant_path) if f.endswith("SubjectiveCs.xlsx")]
    pairs = []
    for eeg_file in sorted(eeg_files):
        prefix = eeg_file.replace("_EEG.xlsx", "")
        match = next((f for f in cs_files if f.startswith(prefix)), None)
        if match is not None:
            pairs.append((eeg_file, match, prefix))
    return pairs


def find_common_span(eeg_millis: np.ndarray, cs_millis: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
    if len(eeg_millis) == 0 or len(cs_millis) == 0:
        return None, None
    start = max(np.min(eeg_millis), np.min(cs_millis))
    end = min(np.max(eeg_millis), np.max(cs_millis))
    if start > end:
        return None, None
    return int(start), int(end)


def _make_uniform_ms(first_ms: int, n: int, fs: int = 300) -> np.ndarray:
    dt = 1000.0 / fs
    return first_ms + np.arange(n, dtype=np.float64) * dt


def smooth_window_labels(arr: np.ndarray, k: int = 3, causal: bool = True) -> np.ndarray:
    if k <= 1 or arr.size == 0:
        return arr.astype(float)
    series = pd.Series(arr, dtype="float64")
    if causal:
        return series.rolling(window=k, min_periods=1).mean().to_numpy()
    return series.rolling(window=k, min_periods=1, center=True).mean().to_numpy()

# window construction
def load_pair(participant_path: str, eeg_file: str, cs_file: str):
    eeg_df = _read_excel(os.path.join(participant_path, eeg_file))
    cs_df = _read_excel(os.path.join(participant_path, cs_file))

    eeg_df = eeg_df.sort_values("Millis", kind="mergesort")
    cs_df = cs_df.sort_values("Millis", kind="mergesort")

    eeg_millis = eeg_df["Millis"].values
    cs_millis = cs_df["Millis"].values
    cs_values = np.clip(cs_df["Rating"].values, 0.0, 1.0)

    cols = list(eeg_df.columns)
    eeg_channels = cols[2:]  # drop "Millis", "Hardware"
    channel_names = [CHANNEL_NAME_MAP.get(ch.lower(), ch) for ch in eeg_channels]
    eeg_raw = eeg_df[eeg_channels].values

    start_ms, end_ms = find_common_span(eeg_millis, cs_millis)
    if start_ms is None:
        return None

    eeg_mask = (eeg_millis >= start_ms) & (eeg_millis <= end_ms)
    cs_mask = (cs_millis >= start_ms) & (cs_millis <= end_ms)

    return dict(
        eeg_millis=eeg_millis[eeg_mask],
        eeg_raw=eeg_raw[eeg_mask],
        cs_millis=cs_millis[cs_mask],
        cs_values=cs_values[cs_mask],
        channel_names=channel_names,
    )

def build_labels_for_pair(
    eeg_millis: np.ndarray,
    cs_millis: np.ndarray,
    cs_values: np.ndarray,
    *,
    window_samples: int,
    step_samples: int,
    fs: int = 300,
) -> pd.DataFrame:
    n = len(eeg_millis)
    if n < window_samples:
        return pd.DataFrame(
            columns=["window_idx", "win_start_idx", "win_end_idx", "win_start_ms", "win_end_ms", "label"]
        )

    uni_ms = _make_uniform_ms(int(eeg_millis[0]), n, fs=fs)
    dt = 1000.0 / fs
    rows, labels = [], []
    last_valid = None
    s_idx = 0
    w = 0

    while s_idx + window_samples <= n:
        e_idx = s_idx + window_samples
        start_ms = uni_ms[s_idx]
        end_ms = start_ms + (window_samples - 1) * dt

        mask = (cs_millis >= start_ms) & (cs_millis <= end_ms)
        if np.any(mask):
            lbl = float(np.mean(cs_values[mask]))
            last_valid = lbl
        else:
            lbl = 0.0 if w == 0 else float(last_valid)

        rows.append((w, s_idx, e_idx, float(start_ms), float(end_ms)))
        labels.append(lbl)

        w += 1
        s_idx += step_samples

    df = pd.DataFrame(rows, columns=["window_idx", "win_start_idx", "win_end_idx", "win_start_ms", "win_end_ms"])
    df["label"] = np.asarray(labels, dtype=np.float32)
    return df


@dataclass
class ParticipantResult:
    eeg_windows: np.ndarray  # (N, C, T)
    labels: np.ndarray  # (N,)
    session_ids: np.ndarray  # (N,)
    channel_names: Sequence[str]


def build_participant_dataset(
    participant_path: str,
    *,
    window_samples: int,
    step_samples: int,
    target_len: int,
    smooth_k: int,
    smooth_causal: bool,
) -> ParticipantResult:
    pairs = discover_pairs(participant_path)
    if not pairs:
        raise FileNotFoundError("No matching '*_EEG.xlsx' / '*SubjectiveCs.xlsx' pairs found.")

    eeg_list, label_list, session_list = [], [], []
    channel_names: Optional[Sequence[str]] = None

    for eeg_file, cs_file, prefix in pairs:
        data = load_pair(participant_path, eeg_file, cs_file)
        if data is None:
            continue

        if channel_names is None:
            channel_names = data["channel_names"]

        df = build_labels_for_pair(
            data["eeg_millis"],
            data["cs_millis"],
            data["cs_values"],
            window_samples=window_samples,
            step_samples=step_samples,
            fs=300,
        )
        if df.empty:
            continue

        labels_sm = smooth_window_labels(df["label"].to_numpy(), k=smooth_k, causal=smooth_causal)
        df["label_sm"] = labels_sm

        eeg_raw = data["eeg_raw"]
        wins = []
        for s_idx, e_idx in zip(df["win_start_idx"], df["win_end_idx"]):
            eeg_win = eeg_raw[int(s_idx) : int(e_idx)]
            eeg_proc = preprocess_eeg(eeg_win)
            if eeg_proc.shape[0] != target_len:
                eeg_proc = resample_poly(eeg_proc, up=target_len, down=eeg_proc.shape[0], axis=0)
            wins.append(eeg_proc.T)  # (C, T)
        eeg_tensor = np.stack(wins, axis=0)

        eeg_list.append(eeg_tensor)
        label_list.append(df["label_sm"].to_numpy(dtype=np.float32))
        session_list.append(np.array([prefix] * len(df), dtype=object))

    if not eeg_list:
        raise RuntimeError("Participant produced no usable windows.")

    return ParticipantResult(
        eeg_windows=np.concatenate(eeg_list, axis=0),
        labels=np.concatenate(label_list, axis=0),
        session_ids=np.concatenate(session_list, axis=0),
        channel_names=channel_names or [],
    )


# dataset builder
def build_dataset(
    data_dir: str,
    *,
    window_samples: int = 900,
    step_samples: int = 900,
    target_len: int = 600,
    smooth_k: int = 3,
    smooth_causal: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Sequence[str]]:
    all_eeg, all_lbls, all_pids, all_sids = [], [], [], []
    channel_names: Optional[Sequence[str]] = None

    for participant in sorted(os.listdir(data_dir)):
        participant_path = os.path.join(data_dir, participant)
        if not os.path.isdir(participant_path):
            continue

        print(f"[eth-preproc] participant={participant}")
        try:
            result = build_participant_dataset(
                participant_path=participant_path,
                window_samples=window_samples,
                step_samples=step_samples,
                target_len=target_len,
                smooth_k=smooth_k,
                smooth_causal=smooth_causal,
            )
        except Exception as exc:
            print(f"[eth-preproc] Skipping {participant}: {exc}")
            continue

        all_eeg.append(result.eeg_windows)
        all_lbls.append(result.labels)
        all_pids.append(np.full(result.labels.shape, participant, dtype=object))
        all_sids.append(np.array([f"{participant}/{sid}" for sid in result.session_ids], dtype=object))

        if channel_names is None:
            channel_names = list(result.channel_names)

        print(f"[eth-preproc] {participant}: {len(result.labels)} windows")

    if not all_eeg:
        raise RuntimeError("No participants produced data.")

    eeg_windows = np.concatenate(all_eeg, axis=0)
    cs_labels = np.concatenate(all_lbls, axis=0)
    participant_ids = np.concatenate(all_pids, axis=0)
    session_ids = np.concatenate(all_sids, axis=0)

    return eeg_windows, cs_labels, participant_ids, session_ids, channel_names or []


def save_dataset(
    out_path: str,
    eeg_windows: np.ndarray,
    cs_labels: np.ndarray,
    participant_ids: np.ndarray,
    session_ids: np.ndarray,
    channel_names: Sequence[str],
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        eeg_windows=eeg_windows,
        cs_labels=cs_labels,
        participant_ids=participant_ids,
        session_ids=session_ids,
        channel_names=np.asarray(channel_names, dtype=object),
    )
    print(f"[eth-preproc] saved {out_path}")

# CLI
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ETH EEG NPZ for downstream models.")
    parser.add_argument("--data_dir", type=str, default="data/ETH/raw")
    parser.add_argument("--out", type=str, default="data/ETH/processed_eeg_dataset.npz")
    parser.add_argument("--window_samples", type=int, default=900)
    parser.add_argument("--step_samples", type=int, default=900)
    parser.add_argument("--target_len", type=int, default=600)
    parser.add_argument("--smooth_k", type=int, default=0)
    parser.add_argument("--smooth_causal", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eeg_windows, cs_labels, participant_ids, session_ids, channel_names = build_dataset(
        data_dir=args.data_dir,
        window_samples=args.window_samples,
        step_samples=args.step_samples,
        target_len=args.target_len,
        smooth_k=args.smooth_k,
        smooth_causal=args.smooth_causal,
    )
    save_dataset(args.out, eeg_windows, cs_labels, participant_ids, session_ids, channel_names)
    print(
        f"[eth-preproc] summary N={len(cs_labels)} "
        f"C={eeg_windows.shape[1]} T={eeg_windows.shape[2]} "
        f"CS range=[{cs_labels.min():.3f}, {cs_labels.max():.3f}] mean={cs_labels.mean():.3f}"
    )


if __name__ == "__main__":
    main()
