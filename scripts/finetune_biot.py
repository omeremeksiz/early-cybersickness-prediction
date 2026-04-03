# scripts/finetune_biot.py
import os
import shutil
from typing import Dict, Optional

import numpy as np
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Subset

from data.ETH import build_biot_finetune_dataset
from models.downstream import BIOTFinetuneModel
from tasks.biot_finetune_module import BIOTFinetuneModule
from utils.folds import (
    default_subject_folds,
    generate_balanced_subject_splits,
    generate_fixed_subject_splits,
)
from utils.logging import log_config, log_config_file
from utils.metrics import (
    benchmark_torch_forward_latency,
    binary_cls_metrics,
    compute_basic_classification_metrics,
    compute_fpr_at_target_recall,
)
from utils.reporting import (
    aggregate_seed_metrics,
    reporting_dir,
    resolve_seeds,
    summarize_classification_metrics,
)
from utils.seed import set_seed

DEFAULT_CONFIG = "configs/finetune_biot.yaml"


def _resolve_config_path(default_path: str) -> str:
    env_path = os.getenv("CONFIG_PATH")
    if env_path:
        return env_path
    job_root = os.getenv("JOB_ROOT")
    if job_root:
        job_cfg = os.path.join(job_root, "config.yaml")
        if os.path.exists(job_cfg):
            return job_cfg
    return default_path


def _snapshot_config(cfg_path: str) -> str:
    job_root = os.getenv("JOB_ROOT")
    if not job_root:
        return cfg_path
    os.makedirs(job_root, exist_ok=True)
    dst_path = os.path.join(job_root, "config.yaml")
    if os.path.abspath(cfg_path) != os.path.abspath(dst_path):
        shutil.copy2(cfg_path, dst_path)
    return dst_path


def _maybe_logger(wcfg: Dict, base_name: str, seed: int, fold: int):
    if not wcfg.get("enabled", False):
        return False
    from pytorch_lightning.loggers import WandbLogger

    jobid = os.getenv("SLURM_JOB_ID", "")
    group = f"{base_name}_job{jobid}" if jobid else base_name
    run_name = f"{base_name}_seed{seed}_fold-{fold}"
    run_id = f"{group}_seed{seed}_fold{fold}"
    logger = WandbLogger(
        project=wcfg.get("project", "early-cybersickness-prediction"),
        save_dir=os.getenv("WANDB_DIR", "outputs/logs"),
        name=run_name,
        group=group,
        id=run_id,
        resume="allow",
        log_model=wcfg.get("log_model", False),
    )
    return logger


def _curve_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    labels = y_true.reshape(-1)
    probs = y_prob.reshape(-1)
    if labels.size == 0:
        return float("nan"), float("nan")
    if np.unique(labels).size < 2:
        prevalence = float(np.mean(labels))
        return 0.5, prevalence
    try:
        auroc = float(roc_auc_score(labels, probs))
        auprc = float(average_precision_score(labels, probs))
    except ValueError:
        prevalence = float(np.mean(labels))
        return 0.5, prevalence
    return auroc, auprc


def _build_dataset(dcfg: Dict, *, max_gap_windows: int):
    channel_pairs = dcfg.get("channel_pairs")
    if channel_pairs is not None:
        channel_pairs = [tuple(pair) for pair in channel_pairs]
    max_input_windows = dcfg.get("max_input_windows")
    max_forecast_windows = dcfg.get("max_forecast_windows")
    max_input_windows = int(max_input_windows) if max_input_windows is not None else None
    max_forecast_windows = int(max_forecast_windows) if max_forecast_windows is not None else None
    return build_biot_finetune_dataset(
        dcfg["npz"],
        input_windows=int(dcfg["input_windows"]),
        forecast_windows=int(dcfg.get("forecast_windows", 0)),
        gap_windows=int(dcfg.get("gap_windows", 0)),
        max_gap_windows=max_gap_windows,
        max_input_windows=max_input_windows,
        max_forecast_windows=max_forecast_windows,
        task=str(dcfg.get("task", "detection")),
        level_tau=float(dcfg.get("level_tau", 0.20)),
        stride=int(dcfg.get("stride", 1)),
        channel_remap=dcfg.get("channel_remap"),
        channel_pairs=channel_pairs,
        target_length=int(dcfg.get("target_length", 2000)),
        resample_mode=dcfg.get("resample_mode", "linear"),
        use_18_channels=bool(dcfg.get("use_18_channels", False)),
        bipolar=bool(dcfg.get("bipolar", True)),
    )


def _run_single_seed(cfg: dict, cfg_path: str, seed: int) -> dict:
    set_seed(seed)

    dcfg = cfg["dataset"]
    mcfg = cfg["model"]
    ocfg = cfg["optimizer"]
    tcfg = cfg.get("trainer", {})
    wcfg = cfg.get("wandb", {})
    loss_cfg = cfg.get("loss", {})
    base_name = wcfg.get("name", "biot_finetune")

    gap_windows = int(dcfg.get("gap_windows", 0))
    max_gap_windows = int(dcfg.get("max_gap_windows", gap_windows))
    dataset = _build_dataset(dcfg, max_gap_windows=gap_windows)
    if max_gap_windows == gap_windows:
        test_dataset = dataset
    else:
        test_dataset = _build_dataset(dcfg, max_gap_windows=max_gap_windows)

    groups = dataset.base.pids[dataset.base.valid_indices]
    uniq_pids = np.unique(groups)
    print(f"Train/val dataset size: {len(dataset)} | Subjects: {len(uniq_pids)}")
    test_groups = test_dataset.base.pids[test_dataset.base.valid_indices]
    test_subjects_all = np.unique(test_groups)
    if test_dataset is dataset:
        print("Test dataset reuses training pool (max_gap equals gap_windows).")
    else:
        print(
            f"Test dataset size (max_gap={max_gap_windows}): {len(test_dataset)} | "
            f"Subjects: {len(test_subjects_all)}"
        )

    batch_size = int(dcfg.get("batch_size", 64))
    num_workers = int(dcfg.get("num_workers", 4))
    pin_memory = bool(dcfg.get("pin_memory", True))
    drop_last = bool(dcfg.get("drop_last", False))
    cls_threshold = float(cfg.get("report", {}).get("threshold", 0.5))
    op_target_recall = float(cfg.get("report", {}).get("target_recall_for_fpr", 0.90))
    benchmark_latency = bool(cfg.get("report", {}).get("benchmark_inference_latency", False))
    latency_warmup_runs = int(cfg.get("report", {}).get("inference_latency_warmup_runs", 30))
    latency_timed_runs = int(cfg.get("report", {}).get("inference_latency_timed_runs", 200))
    scheduler_cfg = ocfg.get("scheduler", {})
    val_ratio = max(0.0, float(tcfg.get("val_ratio", 0.0)))
    use_val_split = val_ratio > 0.0
    fold_mode = str(dcfg.get("folds", "auto")).lower()

    labels_np = dataset.base.seq_labels.detach().cpu().numpy().reshape(-1)
    labels_np_test = test_dataset.base.seq_labels.detach().cpu().numpy().reshape(-1)
    if fold_mode == "fixed":
        subject_folds = default_subject_folds()
        fold_plan, fold_splits = generate_fixed_subject_splits(
            groups,
            labels_np,
            subject_folds=subject_folds,
            val_ratio=val_ratio,
            min_val_per_subject=int(tcfg.get("min_val_per_subject", 1)),
        )
        fold_method = "fixed_subjects"
    else:
        fold_plan, fold_splits = generate_balanced_subject_splits(
            groups,
            labels_np,
            val_ratio=val_ratio,
            min_val_per_subject=int(tcfg.get("min_val_per_subject", 1)),
            min_folds=int(tcfg.get("min_folds", 3)),
            max_folds=int(tcfg.get("max_folds", 8)),
        )
        fold_method = "balanced_subjects"

    scores = []
    baselines = []
    model_metrics = []
    baseline_metrics = []
    auroc_scores = []
    auprc_scores = []
    base_auroc_scores = []
    base_auprc_scores = []
    fpr_at_target_scores = []
    base_fpr_at_target_scores = []
    latency_mean_scores = []
    fold_summaries = []

    def _count_stats(indices: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        idx = np.asarray(indices, dtype=int)
        total = int(idx.size)
        if total == 0:
            return {"samples": 0, "pos": 0, "neg": 0, "ratio": 0.0}
        pos = float(labels[idx].sum())
        neg = float(total - pos)
        ratio = float(pos / total) if total else 0.0
        return {"samples": total, "pos": pos, "neg": neg, "ratio": ratio}

    def _extract_single_input(batch) -> torch.Tensor:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if x.dim() == 0:
            raise ValueError("Benchmark batch input is scalar; expected batched tensor.")
        return x[:1].float()

    total_folds = len(fold_splits)

    for split in fold_splits:
        fold = int(split.index)
        train_idx = np.asarray(split.train_idx, dtype=int)
        val_idx = np.asarray(split.val_idx, dtype=int)
        test_subjects = tuple(split.subjects)
        fold_test_subjects = test_subjects
        test_mask = np.isin(test_groups, test_subjects)
        test_eval_idx = np.nonzero(test_mask)[0]
        if test_eval_idx.size and test_eval_idx.max() >= len(test_dataset):
            overflow = test_eval_idx[test_eval_idx >= len(test_dataset)]
            print(
                f"Warning: dropping {len(overflow)} invalid test indices (>= {len(test_dataset)}) "
                f"for subjects {', '.join(test_subjects)} due to max_gap filtering."
            )
            test_eval_idx = test_eval_idx[test_eval_idx < len(test_dataset)]
        if test_eval_idx.size == 0:
            raise ValueError(
                f"No samples available for test subjects {test_subjects} after enforcing "
                f"max_gap_windows={max_gap_windows}."
            )
        total_train = len(train_idx) + len(val_idx)
        print(f"\n=== Fold {fold}/{total_folds} | Test subjects: {', '.join(test_subjects)} ===")
        print(f"Train={total_train} | Test={len(test_eval_idx)}")
        print(f"Split -> Train={len(train_idx)} | Val={len(val_idx)} | Test={len(test_eval_idx)}")

        train_labels = dataset.base.seq_labels[train_idx].float()
        test_labels = test_dataset.base.seq_labels[test_eval_idx].float()
        train_total = int(train_labels.numel())
        train_pos = int(train_labels.sum().item())
        train_neg = max(train_total - train_pos, 0)
        test_total = int(test_labels.numel())
        test_pos = int(test_labels.sum().item())
        test_neg = max(test_total - test_pos, 0)
        val_total = int(len(val_idx))
        val_pos = int(np.sum(labels_np[val_idx])) if val_total else 0
        val_neg = max(val_total - val_pos, 0)

        def _fmt_dist(total: int, pos: int, neg: int) -> str:
            if total <= 0:
                return "total=0"
            pos_ratio = pos / total
            neg_ratio = neg / total
            return f"total={total}, pos={pos} ({pos_ratio:.1%}), neg={neg} ({neg_ratio:.1%})"

        val_str = _fmt_dist(val_total, val_pos, val_neg) if (use_val_split and val_total) else "total=0"
        print(
            "Label distribution -> "
            f"Train: {_fmt_dist(train_total, train_pos, train_neg)} | "
            f"Val: {val_str} | "
            f"Test: {_fmt_dist(test_total, test_pos, test_neg)}"
        )
        fold_summaries.append(
            {
                "index": fold,
                "subjects": list(test_subjects),
                "counts": {
                    "train": _count_stats(train_idx, labels_np),
                    "val": _count_stats(val_idx, labels_np),
                    "test": _count_stats(test_eval_idx, labels_np_test),
                },
            }
        )

        train_subset = Subset(dataset, train_idx.tolist())
        val_subset = Subset(dataset, val_idx.tolist()) if val_idx.size > 0 else None
        test_subset = Subset(test_dataset, test_eval_idx.tolist())

        train_dl = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_dl = (
            DataLoader(
                val_subset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            if val_subset is not None
            else None
        )
        test_dl = DataLoader(
            test_subset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        callbacks = []
        monitor_metric = str(tcfg.get("monitor", "val_loss"))
        monitor_mode = str(tcfg.get("monitor_mode", "min"))
        patience = int(tcfg.get("early_stop_patience", 5))
        if val_dl is not None:
            if bool(tcfg.get("enable_checkpointing", True)):
                ckpt_dir = os.path.join("outputs", "checkpoints", "biot")
                os.makedirs(ckpt_dir, exist_ok=True)
                callbacks.append(
                    ModelCheckpoint(
                        dirpath=ckpt_dir,
                        monitor=monitor_metric,
                        mode=monitor_mode,
                        save_last=True,
                        filename=f"biot-fold{fold}" + "-{epoch:02d}-{val_loss:.4f}",
                        auto_insert_metric_name=False,
                    )
                )
            callbacks.append(
                EarlyStopping(
                    monitor=monitor_metric,
                    patience=patience,
                    mode=monitor_mode,
                    verbose=True,
                )
            )

        logger = _maybe_logger(wcfg, base_name, seed, fold)

        if logger not in (None, False):
            extras = {
                "fold.index": int(fold),
                "fold.test_subjects": [str(s) for s in fold_test_subjects],
                "seed": int(seed),
            }
            log_config(logger, cfg, extras=extras)
            log_config_file(logger, cfg_path, artifact_name=f"{logger.experiment.name}-cfg")

        n_channels = getattr(dataset, "n_channels", len(dataset.channel_pairs))
        model = BIOTFinetuneModel(
            n_channels=int(n_channels),
            emb_size=int(mcfg.get("emb_size", 256)),
            heads=int(mcfg.get("heads", 8)),
            depth=int(mcfg.get("depth", 4)),
            n_fft=int(mcfg.get("n_fft", 200)),
            hop_length=int(mcfg.get("hop_length", 100)),
            num_targets=int(mcfg.get("num_targets", 1)),
            head_type=str(mcfg.get("head_type", "linear")),
            head_hidden_dims=mcfg.get("head_hidden_dims"),
            dropout=float(mcfg.get("dropout", 0.1)),
            pretrained_path=mcfg.get("pretrained_path"),
            map_location=str(mcfg.get("map_location", "cpu")),
            freeze_backbone=bool(mcfg.get("freeze_backbone", False)),
            freeze_backbone_blocks=int(mcfg.get("freeze_backbone_blocks", 0)),
            attn_layer_dropout=float(mcfg.get("attn_layer_dropout", 0.2)),
            attn_dropout=float(mcfg.get("attn_dropout", 0.2)),
        )

        module = BIOTFinetuneModule(
            model,
            lr=float(ocfg.get("lr", 1e-4)),
            weight_decay=float(ocfg.get("weight_decay", 5e-2)),
            backbone_lr_scale=float(ocfg.get("backbone_lr_scale", 1.0)),
            task=str(mcfg.get("task", "cls")),
            cls_threshold=cls_threshold,
            scheduler_cfg=scheduler_cfg,
            loss_cfg=loss_cfg,
        )

        trainer_kwargs = dict(
            max_epochs=int(tcfg.get("max_epochs", 50)),
            accelerator=tcfg.get("accelerator", "auto"),
            devices=tcfg.get("devices", 1),
            enable_checkpointing=bool(tcfg.get("enable_checkpointing", True)),
            log_every_n_steps=int(tcfg.get("log_every_n_steps", 25)),
            logger=logger,
            deterministic=bool(tcfg.get("deterministic", False)),
        )
        if "gradient_clip_val" in tcfg:
            trainer_kwargs["gradient_clip_val"] = float(tcfg["gradient_clip_val"])
            trainer_kwargs.setdefault("gradient_clip_algorithm", "norm")
        if callbacks:
            trainer_kwargs["callbacks"] = callbacks

        trainer = pl.Trainer(**trainer_kwargs)
        trainer.fit(module, train_dataloaders=train_dl, val_dataloaders=val_dl)
        trainer.test(module, dataloaders=test_dl)

        y_true = module.test_Y_true.numpy().astype(np.float32).reshape(-1, 1)
        y_prob = module.test_Y_pred.numpy().astype(np.float32).reshape(-1, 1)
        latency_stats = None
        if benchmark_latency:
            sample_batch = next(iter(test_dl))
            sample_x = _extract_single_input(sample_batch)
            latency_stats = benchmark_torch_forward_latency(
                module.model,
                sample_x,
                warmup_runs=latency_warmup_runs,
                timed_runs=latency_timed_runs,
            )

        bce = float(
            torch.nn.functional.binary_cross_entropy(
                torch.tensor(y_prob).clamp(1e-7, 1 - 1e-7),
                torch.tensor(y_true),
            ).item()
        )
        acc = float(
            binary_cls_metrics(torch.tensor(y_prob), torch.tensor(y_true), threshold=cls_threshold)
        )

        y_train_fold = train_labels.numpy().astype(np.float32).reshape(-1)
        pos_ratio = float(np.mean(y_train_fold)) if y_train_fold.size else 0.0
        rng = np.random.default_rng(seed + fold)
        yhat_base_prob = rng.binomial(1, pos_ratio, size=y_true.shape).astype(np.float32)
        yhat_base_hard = yhat_base_prob.copy()

        base_bce = float(
            torch.nn.functional.binary_cross_entropy(
                torch.tensor(yhat_base_prob).clamp(1e-7, 1 - 1e-7),
                torch.tensor(y_true),
            ).item()
        )
        base_acc = float(
            binary_cls_metrics(torch.tensor(yhat_base_hard), torch.tensor(y_true), threshold=0.5)
        )

        fold_auroc, fold_auprc = _curve_metrics(y_true, y_prob)
        base_auroc, base_auprc = _curve_metrics(y_true, yhat_base_prob)
        op_metrics = compute_fpr_at_target_recall(y_true, y_prob, target_recall=op_target_recall)
        base_op_metrics = compute_fpr_at_target_recall(y_true, yhat_base_prob, target_recall=op_target_recall)

        model_report = compute_basic_classification_metrics(y_true, y_prob, cls_threshold)
        baseline_report = compute_basic_classification_metrics(y_true, yhat_base_prob, cls_threshold)

        subject_str = ", ".join(str(s) for s in fold_test_subjects)
        print(
            f"[Test subjects {subject_str}] BASE(random p1={pos_ratio:.3f}) -> "
            f"BCE={base_bce:.4f} | ACC={base_acc:.4f}"
        )
        print(
            f"[Test subjects {subject_str}] BIOT                     -> "
            f"BCE={bce:.4f} | ACC={acc:.4f}"
        )

        scores.append((bce, acc))
        baselines.append((base_bce, base_acc))
        auroc_scores.append(fold_auroc)
        auprc_scores.append(fold_auprc)
        base_auroc_scores.append(base_auroc)
        base_auprc_scores.append(base_auprc)
        fpr_at_target_scores.append(float(op_metrics["fpr_at_target_recall"]))
        base_fpr_at_target_scores.append(float(base_op_metrics["fpr_at_target_recall"]))
        model_metrics.append(model_report)
        baseline_metrics.append(baseline_report)
        fold_summaries[-1]["metrics"] = model_report
        fold_summaries[-1]["auroc"] = fold_auroc
        fold_summaries[-1]["auprc"] = fold_auprc
        fold_summaries[-1]["operating_point"] = {
            "target_recall": float(op_target_recall),
            "model": {
                "fpr_at_target_recall": float(op_metrics["fpr_at_target_recall"]),
                "threshold_at_target_recall": float(op_metrics["threshold_at_target_recall"]),
            },
            "baseline": {
                "fpr_at_target_recall": float(base_op_metrics["fpr_at_target_recall"]),
                "threshold_at_target_recall": float(base_op_metrics["threshold_at_target_recall"]),
            },
        }
        if latency_stats is not None:
            latency_mean_scores.append(float(latency_stats["mean_ms"]))
            model_device = next(module.model.parameters()).device
            fold_summaries[-1]["inference_latency"] = {
                "mode": "forward_only",
                "device": str(model_device),
                "batch_size": 1,
                "warmup_runs": int(latency_warmup_runs),
                "timed_runs": int(latency_timed_runs),
                "input_shape": list(sample_x.shape),
                "mean_ms": float(latency_stats["mean_ms"]),
                "std_ms": float(latency_stats["std_ms"]),
                "median_ms": float(latency_stats["median_ms"]),
            }

        if logger not in (None, False):
            logger.log_metrics(
                {
                    "test/acc": float(acc),
                    "test/bce": float(bce),
                    "baseline/acc": float(base_acc),
                    "baseline/bce": float(base_bce),
                    "test/precision": float(model_report["precision"]),
                    "test/recall": float(model_report["recall"]),
                    "test/f1": float(model_report["f1"]),
                    "test/specificity": float(model_report["specificity"]),
                    "test/balanced_accuracy": float(model_report["balanced_accuracy"]),
                    "test/auroc": float(fold_auroc),
                    "test/auprc": float(fold_auprc),
                    f"test/fpr_at_recall_{int(round(op_target_recall * 100))}": float(op_metrics["fpr_at_target_recall"]),
                    "baseline/precision": float(baseline_report["precision"]),
                    "baseline/recall": float(baseline_report["recall"]),
                    "baseline/f1": float(baseline_report["f1"]),
                    "baseline/specificity": float(baseline_report["specificity"]),
                    "baseline/balanced_accuracy": float(baseline_report["balanced_accuracy"]),
                    "baseline/auroc": float(base_auroc),
                    "baseline/auprc": float(base_auprc),
                    f"baseline/fpr_at_recall_{int(round(op_target_recall * 100))}": float(
                        base_op_metrics["fpr_at_target_recall"]
                    ),
                },
                step=fold,
            )
            logger.experiment.finish()

    bces = [s[0] for s in scores]
    accs = [s[1] for s in scores]
    baseline_bces = [s[0] for s in baselines]
    baseline_accs = [s[1] for s in baselines]

    metrics_block = summarize_classification_metrics(
        bces,
        accs,
        baseline_bces,
        baseline_accs,
        model_metrics,
        baseline_metrics,
        auroc_scores,
        auprc_scores,
        base_auroc_scores,
        base_auprc_scores,
    )

    def _entry(values: list[float]) -> Dict[str, float]:
        arr = np.asarray(values, dtype=np.float32)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            return {"mean": float("nan"), "std": float("nan")}
        return {"mean": float(arr.mean()), "std": float(arr.std())}

    op_key = f"fpr_at_recall_{int(round(op_target_recall * 100))}"
    metrics_block[op_key] = {
        "model": _entry(fpr_at_target_scores),
        "baseline": _entry(base_fpr_at_target_scores),
    }
    if latency_mean_scores:
        metrics_block["inference_latency_ms"] = {
            "model": _entry(latency_mean_scores),
        }

    summary = {
        "metrics": metrics_block,
        "fold_plan": {
            "method": fold_method,
            "fold_count": len(fold_plan.folds),
            "global_ratio": round(fold_plan.global_ratio, 6),
            "total_samples": int(fold_plan.total_samples),
            "total_pos": int(fold_plan.total_pos),
        },
        "folds": fold_summaries,
    }

    return summary


def _reshape_latency_metrics(report: dict) -> dict:
    """Merge latency summary keys into a single nested block for readability."""
    if not isinstance(report, dict):
        return report

    def _merge_block(block: dict) -> None:
        if not isinstance(block, dict):
            return
        mean_entry = block.pop("inference_latency_ms", None)
        if mean_entry is None:
            return

        latency_block = block.setdefault("inference_latency", {})
        # Preserve any variants if added later; currently only "model" is present.
        variants = set(mean_entry.keys()) if isinstance(mean_entry, dict) else set()

        for variant in sorted(variants):
            variant_block = latency_block.setdefault(variant, {})
            if isinstance(mean_entry, dict) and variant in mean_entry:
                variant_block["mean_ms"] = mean_entry[variant]

    per_seed = report.get("per_seed", {})
    if isinstance(per_seed, dict):
        for seed_metrics in per_seed.values():
            _merge_block(seed_metrics)
    _merge_block(report.get("aggregate", {}))
    return report


def main():
    cfg_path = _resolve_config_path(DEFAULT_CONFIG)
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg_path = _snapshot_config(cfg_path)

    seeds = resolve_seeds(cfg)
    out_dir = reporting_dir()
    os.makedirs(out_dir, exist_ok=True)

    per_seed_metrics = {}
    per_seed_metadata = {}

    for seed in seeds:
        print(f"\n##### Running seed {seed} #####")
        summary = _run_single_seed(cfg, cfg_path, int(seed))
        per_seed_metrics[int(seed)] = summary["metrics"]
        per_seed_metadata[int(seed)] = {
            "seed": int(seed),
            "fold_plan": summary["fold_plan"],
            "folds": summary["folds"],
        }

    metrics_report = {
        "seeds": [int(s) for s in seeds],
        "per_seed": per_seed_metrics,
        "aggregate": aggregate_seed_metrics(per_seed_metrics),
    }
    metrics_report = _reshape_latency_metrics(metrics_report)
    metrics_path = os.path.join(out_dir, "biot_finetune_metrics.yaml")
    with open(metrics_path, "w") as f:
        yaml.safe_dump(metrics_report, f, sort_keys=False)

    metadata_report = {
        "seeds": [int(s) for s in seeds],
        "runs": per_seed_metadata,
    }
    metadata_path = os.path.join(out_dir, "biot_finetune_metadata.yaml")
    with open(metadata_path, "w") as f:
        yaml.safe_dump(metadata_report, f, sort_keys=False)

    print(f"Saved per-seed metrics to {metrics_path}")
    print(f"Saved metadata (fold details) to {metadata_path}")


if __name__ == "__main__":
    main()
