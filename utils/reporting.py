# utils/reporting.py
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any, Dict

import numpy as np


def resolve_seeds(cfg: Mapping[str, Any]) -> list[int]:
    """Return a list of seeds from the config, falling back to a single seed."""
    seeds = cfg.get("seeds")
    if seeds is None:
        seed_val = cfg.get("seed", 42)
        if isinstance(seed_val, (list, tuple)):
            return [int(s) for s in seed_val]
        return [int(seed_val)]
    if isinstance(seeds, (int, str)):
        return [int(seeds)]
    return [int(s) for s in seeds]


def reporting_dir(default_dir: str = os.path.join("outputs", "reports")) -> str:
    """Return the directory to write report artifacts to, honoring JOB_ROOT when set."""
    job_root = os.getenv("JOB_ROOT")
    if job_root:
        os.makedirs(job_root, exist_ok=True)
        return job_root
    os.makedirs(default_dir, exist_ok=True)
    return default_dir


def _nan_mean_std(values: list[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std())


def summarize_classification_metrics(
    bces: list[float],
    accs: list[float],
    base_bces: list[float],
    base_accs: list[float],
    model_metrics: list[Dict[str, float]],
    baseline_metrics: list[Dict[str, float]],
    auroc_scores: list[float],
    auprc_scores: list[float],
    base_auroc_scores: list[float],
    base_auprc_scores: list[float],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Build a structured metric summary (mean/std) for a single seed run."""
    from utils.metrics import aggregate_classification_metrics

    metrics_block: Dict[str, Dict[str, Dict[str, float]]] = {}

    def _entry(values: list[float]) -> Dict[str, float]:
        mean, std = _nan_mean_std(values)
        return {"mean": mean, "std": std}

    metrics_block["bce"] = {
        "model": _entry(bces),
        "baseline": _entry(base_bces),
    }
    metrics_block["accuracy"] = {
        "model": _entry(accs),
        "baseline": _entry(base_accs),
    }

    aggregated_model = aggregate_classification_metrics(model_metrics)
    aggregated_baseline = aggregate_classification_metrics(baseline_metrics)

    for key in ["precision", "recall", "f1", "specificity", "balanced_accuracy"]:
        metrics_block[key] = {
            "model": {
                "mean": float(aggregated_model["mean"].get(key, float("nan"))),
                "std": float(aggregated_model["std"].get(key, float("nan"))),
            },
            "baseline": {
                "mean": float(aggregated_baseline["mean"].get(key, float("nan"))),
                "std": float(aggregated_baseline["std"].get(key, float("nan"))),
            },
        }

    metrics_block["auroc"] = {
        "model": _entry(auroc_scores),
        "baseline": _entry(base_auroc_scores),
    }
    metrics_block["auprc"] = {
        "model": _entry(auprc_scores),
        "baseline": _entry(base_auprc_scores),
    }

    return metrics_block


def aggregate_seed_metrics(per_seed_metrics: Mapping[int, Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Aggregate metrics across seeds (mean/std of the per-seed means)."""
    aggregated: Dict[str, Dict[str, Dict[str, float]]] = {}
    if not per_seed_metrics:
        return aggregated

    metric_keys: set[str] = set()
    variant_keys: Dict[str, set[str]] = {}

    for metrics in per_seed_metrics.values():
        metric_keys.update(metrics.keys())
        for metric_name, metric_vals in metrics.items():
            variant_keys.setdefault(metric_name, set()).update(metric_vals.keys())

    for metric in metric_keys:
        aggregated[metric] = {}
        for variant in variant_keys.get(metric, []):
            vals = []
            for seed_metrics in per_seed_metrics.values():
                mean_val = seed_metrics.get(metric, {}).get(variant, {}).get("mean")
                if mean_val is None or math.isnan(mean_val):
                    continue
                vals.append(float(mean_val))
            aggregated[metric][variant] = {
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "std": float(np.std(vals)) if vals else float("nan"),
            }
    return aggregated
