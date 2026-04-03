# utils/folds.py
"""Utilities for planning balanced subject-level folds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from .splits import tail_validation_split


@dataclass(frozen=True)
class FoldAllocation:
    subjects: Tuple[str, ...]
    total: int
    pos: int
    neg: int
    ratio: float


@dataclass(frozen=True)
class FoldPlanResult:
    folds: List[FoldAllocation]
    global_ratio: float
    total_samples: int
    total_pos: int


@dataclass(frozen=True)
class FoldSplit:
    index: int
    subjects: Tuple[str, ...]
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def _as_str_array(groups: Sequence) -> np.ndarray:
    return np.asarray([str(g) for g in groups], dtype=object)


def _subject_stats(groups: np.ndarray, labels: np.ndarray) -> List[dict]:
    if groups.shape[0] != labels.shape[0]:
        raise ValueError("groups and labels must have the same length.")
    uniq, inverse = np.unique(groups, return_inverse=True)
    totals = np.bincount(inverse).astype(np.int64)
    pos_counts = np.bincount(inverse, weights=labels).astype(np.float64)
    stats = []
    for idx, pid in enumerate(uniq):
        total = int(totals[idx])
        pos = int(round(pos_counts[idx]))
        neg = max(total - pos, 0)
        ratio = pos / total if total else 0.0
        stats.append({"pid": str(pid), "total": total, "pos": pos, "neg": neg, "ratio": ratio})
    return stats


def _fold_score(
    fold: dict,
    subj: dict,
    *,
    global_ratio: float,
    target_total: float,
    target_pos: float,
    size_weight: float,
    pos_weight: float,
) -> float:
    total = fold["total"] + subj["total"]
    pos = fold["pos"] + subj["pos"]
    if total <= 0:
        ratio_pen = abs(global_ratio)
    else:
        ratio_pen = abs((pos / total) - global_ratio)
    size_pen = abs(total - target_total) / target_total if target_total else 0.0
    pos_pen = abs(pos - target_pos) / target_pos if target_pos else 0.0
    return ratio_pen + size_weight * size_pen + pos_weight * pos_pen


def _build_folds(
    stats: List[dict],
    *,
    k: int,
    global_ratio: float,
    size_weight: float,
    pos_weight: float,
) -> List[FoldAllocation]:
    if k <= 0:
        raise ValueError("Fold count must be positive.")
    ordered = sorted(stats, key=lambda s: (s["pos"], s["total"], s["pid"]), reverse=True)
    seeds = ordered[:k]
    remaining = ordered[k:]

    folds = [
        {"subjects": [seed["pid"]], "total": seed["total"], "pos": seed["pos"]}
        for seed in seeds
    ]
    total_samples = sum(stat["total"] for stat in stats)
    total_pos = sum(stat["pos"] for stat in stats)
    target_total = total_samples / k if k else 0.0
    target_pos = total_pos / k if k else 0.0

    for subj in remaining:
        best_idx = 0
        best_score = float("inf")
        for idx, fold in enumerate(folds):
            score = _fold_score(
                fold,
                subj,
                global_ratio=global_ratio,
                target_total=target_total,
                target_pos=target_pos,
                size_weight=size_weight,
                pos_weight=pos_weight,
            )
            if score < best_score:
                best_score = score
                best_idx = idx
        folds[best_idx]["subjects"].append(subj["pid"])
        folds[best_idx]["total"] += subj["total"]
        folds[best_idx]["pos"] += subj["pos"]

    allocations: List[FoldAllocation] = []
    for fold in folds:
        total = int(fold["total"])
        pos = int(fold["pos"])
        neg = max(total - pos, 0)
        ratio = pos / total if total else 0.0
        allocations.append(
            FoldAllocation(
                subjects=tuple(sorted(fold["subjects"])),
                total=total,
                pos=pos,
                neg=neg,
                ratio=ratio,
            )
        )
    return allocations


def _evaluate_folds(allocations: Sequence[FoldAllocation], global_ratio: float) -> Tuple[float, int]:
    if not allocations:
        return float("inf"), 0
    ratios = [fold.ratio for fold in allocations]
    totals = [fold.total for fold in allocations]
    ratio_dev = max(abs(r - global_ratio) for r in ratios)
    size_span = max(totals) - min(totals) if len(totals) > 1 else 0
    return ratio_dev, size_span


def plan_balanced_subject_folds(
    groups: Sequence,
    labels: Sequence,
    *,
    min_folds: int = 3,
    max_folds: int = 8,
    size_weight: float = 0.5,
    pos_weight: float = 0.25,
) -> FoldPlanResult:
    group_tokens = _as_str_array(groups)
    label_arr = np.asarray(labels, dtype=np.float64).reshape(-1)
    if group_tokens.shape[0] != label_arr.shape[0]:
        raise ValueError("groups and labels must share the same length.")
    stats = _subject_stats(group_tokens, label_arr)
    if not stats:
        raise ValueError("No subjects available to build folds.")

    total_samples = sum(stat["total"] for stat in stats)
    total_pos = sum(stat["pos"] for stat in stats)
    global_ratio = total_pos / total_samples if total_samples else 0.0

    subject_count = len(stats)
    min_k = max(1, min(subject_count, min_folds))
    max_k = max(1, min(subject_count, max_folds))
    if min_k > max_k:
        min_k = max_k

    best_allocations: List[FoldAllocation] | None = None
    best_tuple: Tuple[float, int, int] | None = None

    for k in range(min_k, max_k + 1):
        allocations = _build_folds(
            stats,
            k=k,
            global_ratio=global_ratio,
            size_weight=size_weight,
            pos_weight=pos_weight,
        )
        ratio_dev, size_span = _evaluate_folds(allocations, global_ratio)
        score = (ratio_dev, size_span, -k)
        if best_tuple is None or score < best_tuple:
            best_tuple = score
            best_allocations = allocations

    assert best_allocations is not None
    return FoldPlanResult(
        folds=best_allocations,
        global_ratio=global_ratio,
        total_samples=total_samples,
        total_pos=total_pos,
    )


def _allocations_from_subject_lists(
    group_tokens: np.ndarray,
    label_arr: np.ndarray,
    subject_folds: Sequence[Sequence[str]],
) -> List[FoldAllocation]:
    allocations: List[FoldAllocation] = []
    seen = set()
    for subjects in subject_folds:
        normalized = tuple(sorted(str(s) for s in subjects))
        mask = np.isin(group_tokens, normalized)
        idx = np.flatnonzero(mask)
        total = int(idx.size)
        pos = int(np.sum(label_arr[idx])) if total else 0
        neg = max(total - pos, 0)
        ratio = pos / total if total else 0.0
        allocations.append(
            FoldAllocation(
                subjects=normalized,
                total=total,
                pos=pos,
                neg=neg,
                ratio=ratio,
            )
        )
        seen.update(normalized)
    unused = set(group_tokens.astype(str)) - seen
    if unused:
        raise ValueError(f"Subjects missing from fixed folds: {', '.join(sorted(unused))}")
    return allocations


def _build_splits_from_allocations(
    allocations: Sequence[FoldAllocation],
    group_tokens: np.ndarray,
    *,
    val_ratio: float,
    min_val_per_subject: int,
) -> List[FoldSplit]:
    splits: List[FoldSplit] = []
    for idx, allocation in enumerate(allocations, start=1):
        mask = np.isin(group_tokens, allocation.subjects)
        test_idx = np.flatnonzero(mask)
        trainval_idx = np.flatnonzero(~mask)
        train_idx, val_idx = tail_validation_split(
            trainval_idx,
            group_tokens,
            val_ratio=val_ratio,
            min_val_per_subject=min_val_per_subject,
        )
        splits.append(
            FoldSplit(
                index=idx,
                subjects=allocation.subjects,
                train_idx=train_idx.astype(int, copy=False),
                val_idx=val_idx.astype(int, copy=False),
                test_idx=test_idx.astype(int, copy=False),
            )
        )
    return splits


def generate_balanced_subject_splits(
    groups: Sequence,
    labels: Sequence,
    *,
    val_ratio: float = 0.1,
    min_val_per_subject: int = 1,
    min_folds: int = 3,
    max_folds: int = 8,
    size_weight: float = 0.5,
    pos_weight: float = 0.25,
) -> Tuple[FoldPlanResult, List[FoldSplit]]:
    plan = plan_balanced_subject_folds(
        groups,
        labels,
        min_folds=min_folds,
        max_folds=max_folds,
        size_weight=size_weight,
        pos_weight=pos_weight,
    )
    group_tokens = _as_str_array(groups)
    splits = _build_splits_from_allocations(
        plan.folds,
        group_tokens,
        val_ratio=val_ratio,
        min_val_per_subject=min_val_per_subject,
    )
    return plan, splits


ETH_DEFAULT_SUBJECT_FOLDS: List[Tuple[str, ...]] = [
    ("0007", "1102"),
    ("0002", "1001", "1101"),
    ("0001", "0003", "0005", "1003"),
    ("1000",),
    ("0006", "1002", "1004"),
]


def default_subject_folds() -> List[Tuple[str, ...]]:
    return [tuple(fold) for fold in ETH_DEFAULT_SUBJECT_FOLDS]


def generate_fixed_subject_splits(
    groups: Sequence,
    labels: Sequence,
    subject_folds: Sequence[Sequence[str]],
    *,
    val_ratio: float = 0.1,
    min_val_per_subject: int = 1,
) -> Tuple[FoldPlanResult, List[FoldSplit]]:
    group_tokens = _as_str_array(groups)
    label_arr = np.asarray(labels, dtype=np.float64).reshape(-1)
    allocations = _allocations_from_subject_lists(group_tokens, label_arr, subject_folds)
    total_samples = sum(f.total for f in allocations)
    total_pos = sum(f.pos for f in allocations)
    global_ratio = total_pos / total_samples if total_samples else 0.0
    plan = FoldPlanResult(
        folds=allocations,
        global_ratio=global_ratio,
        total_samples=total_samples,
        total_pos=total_pos,
    )
    splits = _build_splits_from_allocations(
        allocations,
        group_tokens,
        val_ratio=val_ratio,
        min_val_per_subject=min_val_per_subject,
    )
    return plan, splits
