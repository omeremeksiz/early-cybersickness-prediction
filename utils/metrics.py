# utils/metrics.py
from __future__ import annotations

import time
from typing import Dict, Iterable

import numpy as np
import torch
from sklearn.metrics import roc_curve


def binary_cls_metrics(probs: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-8):
    if target.dim() == 1:
        target = target.unsqueeze(1)
    if probs.dim() == 1:
        probs = probs.unsqueeze(1)

    target = target.float()
    preds = (probs >= threshold).float()

    acc = (preds == target).float().mean()

    return acc


def compute_basic_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    labels = y_true.reshape(-1)
    probs = y_prob.reshape(-1)
    preds = (probs >= threshold).astype(np.float32)

    tp = float(np.sum((preds == 1) & (labels == 1)))
    fp = float(np.sum((preds == 1) & (labels == 0)))
    tn = float(np.sum((preds == 0) & (labels == 0)))
    fn = float(np.sum((preds == 0) & (labels == 1)))

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    specificity = tn / (tn + fp) if tn + fp > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    balanced = 0.5 * (recall + specificity)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def aggregate_classification_metrics(metrics: Iterable[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    metrics = list(metrics)
    if not metrics:
        return {"mean": {}, "std": {}}

    keys = metrics[0].keys()
    stacked = {k: np.array([m[k] for m in metrics], dtype=np.float32) for k in keys}

    mean = {}
    std = {}
    for k, arr in stacked.items():
        mean[k] = float(np.nanmean(arr))
        std[k] = float(np.nanstd(arr))
    return {"mean": mean, "std": std}


def compute_fpr_at_target_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    target_recall: float = 0.90,
) -> Dict[str, float]:
    """Compute FPR at a target recall (TPR) from the test ROC curve.

    This is a test-curve summary metric: the operating point is read from the test ROC
    curve itself (not calibrated on validation data).
    """
    labels = np.asarray(y_true).reshape(-1).astype(np.float32)
    probs = np.asarray(y_prob).reshape(-1).astype(np.float32)

    target = float(np.clip(target_recall, 0.0, 1.0))
    if labels.size == 0:
        return {
            "fpr_at_target_recall": float("nan"),
            "threshold_at_target_recall": float("nan"),
            "target_recall": target,
        }
    if np.unique(labels).size < 2:
        # ROC-based operating metrics are undefined when only one class is present.
        return {
            "fpr_at_target_recall": float("nan"),
            "threshold_at_target_recall": float("nan"),
            "target_recall": target,
        }

    fpr, tpr, thresholds = roc_curve(labels, probs)

    # roc_curve returns non-decreasing TPR/FPR. Interpolate FPR at requested recall.
    fpr_at_target = float(np.interp(target, tpr, fpr))

    # Report the threshold from the first point achieving the target recall.
    hit = np.flatnonzero(tpr >= target)
    if hit.size > 0:
        thr_at_target = float(thresholds[int(hit[0])])
        if not np.isfinite(thr_at_target):
            thr_at_target = float("nan")
    else:
        thr_at_target = float("nan")

    return {
        "fpr_at_target_recall": fpr_at_target,
        "threshold_at_target_recall": thr_at_target,
        "target_recall": target,
    }


def benchmark_torch_forward_latency(
    model: torch.nn.Module,
    x: torch.Tensor,
    *,
    warmup_runs: int = 30,
    timed_runs: int = 200,
) -> Dict[str, float]:
    """Benchmark model forward latency (batch-1 friendly) in milliseconds.

    This measures model forward-pass time only (no dataloader / metric overhead).
    """
    if not torch.is_tensor(x):
        raise TypeError("x must be a torch.Tensor.")
    if x.dim() == 0:
        raise ValueError("x must include a batch dimension.")

    model.eval()

    try:
        first_param = next(model.parameters())
        device = first_param.device
    except StopIteration:
        device = x.device

    sample = x.to(device)
    is_cuda = device.type == "cuda"

    warmup_runs = max(0, int(warmup_runs))
    timed_runs = max(1, int(timed_runs))
    times_ms: list[float] = []

    with torch.inference_mode():
        for _ in range(warmup_runs):
            _ = model(sample)
        if is_cuda:
            torch.cuda.synchronize(device)

        for _ in range(timed_runs):
            if is_cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = model(sample)
                end.record()
                torch.cuda.synchronize(device)
                times_ms.append(float(start.elapsed_time(end)))
            else:
                t0 = time.perf_counter()
                _ = model(sample)
                t1 = time.perf_counter()
                times_ms.append(float((t1 - t0) * 1000.0))

    arr = np.asarray(times_ms, dtype=np.float32)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "median_ms": float(np.median(arr)),
        "warmup_runs": float(warmup_runs),
        "timed_runs": float(timed_runs),
    }
