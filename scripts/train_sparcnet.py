# scripts/train_sparcnet.py
import os
import shutil

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Subset

from data.ETH import SPaRCNetDataset
from utils.folds import (
    default_subject_folds,
    generate_balanced_subject_splits,
    generate_fixed_subject_splits,
)
from utils.seed import set_seed
from utils.metrics import (
    benchmark_torch_forward_latency,
    binary_cls_metrics,
    compute_basic_classification_metrics,
    compute_fpr_at_target_recall,
)
from utils.logging import log_config, log_config_file
from utils.reporting import (
    aggregate_seed_metrics,
    reporting_dir,
    resolve_seeds,
    summarize_classification_metrics,
)
from tasks.cs_module import CSDownstreamModule
from models.downstream import SPaRCNetModel


DEFAULT_CONFIG = "configs/sparcnet.yaml"


def _curve_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    labels = np.asarray(y_true).reshape(-1)
    probs = np.asarray(y_prob).reshape(-1)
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


def _run_single_seed(cfg: dict, cfg_path: str, seed: int) -> dict:
    set_seed(seed)

    dcfg = cfg["dataset"]
    tcfg = cfg.get("trainer", {})
    mcfg = cfg["model"]["params"].copy()
    wcfg = cfg.get("wandb", {})
    loss_cfg = cfg.get("loss", {})

    task = dcfg.get("task", "forecasting")

    base = wcfg.get("name", "sparcnet")
    jobid = os.getenv("SLURM_JOB_ID", "")
    group = f"{base}_job{jobid}" if jobid else base

    input_windows = int(dcfg["input_windows"])
    forecast_windows = int(dcfg["forecast_windows"])
    gap_windows = int(dcfg.get("gap_windows", 0))
    max_gap_windows = int(dcfg.get("max_gap_windows", gap_windows))
    target_length = int(dcfg.get("target_length", 2000))
    resample_mode = str(dcfg.get("resample_mode", "linear"))
    max_input_windows = dcfg.get("max_input_windows")
    max_forecast_windows = dcfg.get("max_forecast_windows")
    max_input_windows = int(max_input_windows) if max_input_windows is not None else None
    max_forecast_windows = int(max_forecast_windows) if max_forecast_windows is not None else None

    ds = SPaRCNetDataset(
        dcfg["npz"],
        input_windows=input_windows,
        forecast_windows=forecast_windows,
        gap_windows=gap_windows,
        max_gap_windows=gap_windows,
        max_input_windows=max_input_windows,
        max_forecast_windows=max_forecast_windows,
        task=task,
        level_tau=float(dcfg.get("level_tau", 0.20)),
        stride=int(dcfg.get("stride", 1)),
        channel_remap=dcfg.get("channel_remap"),
        target_length=target_length,
        resample_mode=resample_mode,
    )
    if max_gap_windows == gap_windows:
        test_ds = ds
    else:
        test_ds = SPaRCNetDataset(
            dcfg["npz"],
            input_windows=input_windows,
            forecast_windows=forecast_windows,
            gap_windows=gap_windows,
            max_gap_windows=max_gap_windows,
            max_input_windows=max_input_windows,
            max_forecast_windows=max_forecast_windows,
            task=task,
            level_tau=float(dcfg.get("level_tau", 0.20)),
            stride=int(dcfg.get("stride", 1)),
            channel_remap=dcfg.get("channel_remap"),
            target_length=target_length,
            resample_mode=resample_mode,
        )

    train_groups = ds.pids[ds.valid_indices]
    train_subjects = np.unique(train_groups)
    print(f"Train/val dataset size: {len(ds)} | Subjects: {len(train_subjects)} | task={task}")
    groups = train_groups
    test_groups = test_ds.pids[test_ds.valid_indices]
    test_subjects_all = np.unique(test_groups)
    if test_ds is ds:
        print(f"Test dataset size (max_gap={max_gap_windows}): {len(test_ds)} | Subjects: {len(test_subjects_all)}")
    else:
        print(
            f"Test dataset size (max_gap={max_gap_windows}): {len(test_ds)} | "
            f"Subjects: {len(test_subjects_all)}"
        )

    batch_size = int(dcfg.get("batch_size", 64))
    num_workers = int(dcfg.get("num_workers", 4))
    pin_memory = bool(dcfg.get("pin_memory", True))
    thr = float(cfg.get("report", {}).get("threshold", 0.5))
    op_target_recall = float(cfg.get("report", {}).get("target_recall_for_fpr", 0.90))
    benchmark_latency = bool(cfg.get("report", {}).get("benchmark_inference_latency", False))
    latency_warmup_runs = int(cfg.get("report", {}).get("inference_latency_warmup_runs", 30))
    latency_timed_runs = int(cfg.get("report", {}).get("inference_latency_timed_runs", 200))
    val_ratio = max(0.0, float(tcfg.get("val_ratio", 0.0)))
    use_val_split = val_ratio > 0.0
    fold_mode = str(dcfg.get("folds", "auto")).lower()

    labels_np = ds.seq_labels.detach().cpu().numpy().reshape(-1)
    labels_np_test = test_ds.seq_labels.detach().cpu().numpy().reshape(-1)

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

    bces, accs = [], []
    base_bces, base_accs = [], []
    model_metrics, baseline_metrics = [], []
    auroc_scores, auprc_scores = [], []
    base_auroc_scores, base_auprc_scores = [], []
    fpr_at_target_scores = []
    base_fpr_at_target_scores = []
    latency_mean_scores = []
    fold_summaries = []

    def _count_stats(indices: np.ndarray, labels: np.ndarray) -> dict:
        idx = np.asarray(indices, dtype=int)
        total = int(idx.size)
        if total == 0:
            return {"samples": 0, "pos": 0, "neg": 0, "ratio": 0.0}
        pos = int(np.sum(labels[idx]))
        neg = max(total - pos, 0)
        ratio = pos / total if total else 0.0
        return {"samples": total, "pos": pos, "neg": neg, "ratio": round(ratio, 4)}

    def _extract_single_input(batch) -> torch.Tensor:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if x.dim() == 0:
            raise ValueError("Benchmark batch input is scalar; expected batched tensor.")
        return x[:1].float()

    total_folds = len(fold_splits)

    for split in fold_splits:
        fold = split.index
        train_idx = split.train_idx
        val_idx = split.val_idx
        test_subjects = split.subjects
        test_mask = np.isin(test_groups, test_subjects)
        test_eval_idx = np.nonzero(test_mask)[0]
        if test_eval_idx.size == 0:
            raise ValueError(
                f"No samples available for test subjects {test_subjects} after enforcing max_gap_windows={max_gap_windows}."
            )

        print(f"\n=== Fold {fold}/{total_folds} | Test subjects: {', '.join(test_subjects)} ===")
        total_train = len(train_idx) + len(val_idx)
        print(f"Train={total_train} | Test={len(test_eval_idx)}")
        print(f"Split -> Train={len(train_idx)} | Val={len(val_idx)} | Test={len(test_eval_idx)}")

        train_labels = ds.seq_labels[train_idx].float()
        test_labels = test_ds.seq_labels[test_eval_idx].float()
        pos_count = float(train_labels.sum().item())
        total_count = float(train_labels.numel())

        train_total = int(total_count)
        train_pos = int(pos_count)
        train_neg = int(max(train_total - train_pos, 0))
        test_total = int(test_labels.numel())
        test_pos = int(test_labels.sum().item())
        test_neg = int(max(test_total - test_pos, 0))

        val_total = int(len(val_idx))
        val_pos = int(np.sum(labels_np[val_idx])) if val_total else 0
        val_neg = max(val_total - val_pos, 0)

        def _fmt_dist(total: int, pos: int, neg: int) -> str:
            if total <= 0:
                return "total=0"
            pos_ratio = pos / total
            neg_ratio = neg / total
            return f"total={total}, pos={pos} ({pos_ratio:.1%}), neg={neg} ({neg_ratio:.1%})"

        val_str = _fmt_dist(val_total, val_pos, val_neg) if (use_val_split and len(val_idx)) else "total=0"
        print(
            "Label distribution -> "
            f"Train: {_fmt_dist(train_total, train_pos, train_neg)} | "
            f"Val: {val_str} | "
            f"Test: {_fmt_dist(test_total, test_pos, test_neg)}"
        )
        fold_summaries.append(
            {
                "index": int(fold),
                "subjects": list(test_subjects),
                "counts": {
                    "train": _count_stats(train_idx, labels_np),
                    "val": _count_stats(val_idx, labels_np),
                    "test": _count_stats(test_eval_idx, labels_np_test),
                },
            }
        )

        logger = None
        if wcfg.get("enabled", False):
            from pytorch_lightning.loggers import WandbLogger

            run_name = f"{base}_seed{seed}_fold-{fold}"
            run_id = f"{group}_seed{seed}_fold{fold}"
            logger = WandbLogger(
                project=wcfg.get("project", "early-cybersickness-prediction"),
                save_dir=os.getenv("WANDB_DIR", "outputs/logs"),
                group=group,
                name=run_name,
                id=run_id,
                resume="allow",
                log_model=wcfg.get("log_model", False),
            )
            log_config(
                logger,
                cfg,
                extras={
                    "fold.index": int(fold),
                    "fold.test_subjects": list(test_subjects),
                    "seed": int(seed),
                },
            )
            log_config_file(logger, cfg_path, artifact_name=f"{run_name}-cfg")

        train_ds = Subset(ds, train_idx)
        val_ds = Subset(ds, val_idx) if use_val_split else None
        test_ds_eval = Subset(test_ds, test_eval_idx)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            if val_ds is not None
            else None
        )
        test_loader = DataLoader(
            test_ds_eval,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        in_channels = int(train_ds[0][0].shape[0])
        mcfg["in_channels_eeg"] = in_channels
        mcfg["sample_length"] = target_length
        model = SPaRCNetModel(n_outputs=int(cfg["model"].get("n_outputs", 1)), **mcfg)
        module = CSDownstreamModule(
            model,
            lr=float(cfg.get("optimizer", {}).get("lr", 1e-3)),
            weight_decay=float(cfg.get("optimizer", {}).get("weight_decay", 1e-2)),
            task=str(cfg["model"].get("task", "cls")),
            cls_threshold=thr,
            loss_cfg=loss_cfg,
            scheduler_cfg=dict(cfg.get("optimizer", {}).get("scheduler", {})),
        )

        logger = logger if logger is not None else False
        callbacks = []
        monitor_metric = str(tcfg.get("monitor", "val_loss"))
        monitor_mode = str(tcfg.get("monitor_mode", "min"))
        patience = int(tcfg.get("early_stop_patience", 5))
        ckpt_cb = None
        if val_loader is not None:
            ckpt_dir = os.path.join(reporting_dir(), "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_cb = ModelCheckpoint(
                dirpath=ckpt_dir,
                monitor=monitor_metric,
                mode=monitor_mode,
                save_top_k=1,
                save_last=True,
                filename="{epoch:02d}",
            )
            callbacks.append(ckpt_cb)
            callbacks.append(
                EarlyStopping(
                    monitor=monitor_metric,
                    mode=monitor_mode,
                    patience=patience,
                    verbose=True,
                )
            )

        trainer = pl.Trainer(
            max_epochs=int(tcfg.get("max_epochs", 50)),
            accelerator=tcfg.get("accelerator", "auto"),
            devices=tcfg.get("devices", 1),
            log_every_n_steps=int(tcfg.get("log_every_n_steps", 25)),
            enable_checkpointing=bool(tcfg.get("enable_checkpointing", True)),
            callbacks=callbacks if callbacks else None,
            deterministic=bool(tcfg.get("deterministic", False)),
            gradient_clip_val=float(tcfg.get("gradient_clip_val", 0.0)),
            logger=logger,
        )

        print(f"Training fold {fold} with {len(train_ds)} samples...")
        trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
        if ckpt_cb is not None:
            best_path = ckpt_cb.best_model_path or ckpt_cb.last_model_path
            if best_path and os.path.isfile(best_path):
                print(f"Loading best checkpoint from {best_path}")
                module = CSDownstreamModule.load_from_checkpoint(best_path, model=model)
            else:
                print("No checkpoint file found; skipping checkpoint reload.")

        print("Evaluating on test set...")
        trainer.test(module, dataloaders=test_loader)

        y_true = module.test_Y_true.numpy().astype(np.float32).reshape(-1, 1)
        y_prob = module.test_Y_pred.numpy().astype(np.float32).reshape(-1, 1)
        y_pred = (y_prob >= thr).astype(np.float32)
        latency_stats = None
        if benchmark_latency:
            sample_batch = next(iter(test_loader))
            sample_x = _extract_single_input(sample_batch)
            latency_stats = benchmark_torch_forward_latency(
                module.model,
                sample_x,
                warmup_runs=latency_warmup_runs,
                timed_runs=latency_timed_runs,
            )

        with torch.no_grad():
            bce = float(
                F.binary_cross_entropy(
                    torch.tensor(y_prob).clamp(1e-7, 1 - 1e-7),
                    torch.tensor(y_true),
                ).item()
            )
        acc = float(binary_cls_metrics(torch.tensor(y_prob), torch.tensor(y_true), threshold=thr))

        y_train_fold = train_labels.numpy().astype(np.float32).reshape(-1)
        pos_ratio = float(np.mean(y_train_fold)) if y_train_fold.size else 0.0
        rng = np.random.default_rng(seed + fold)
        yhat_base_prob = rng.binomial(1, pos_ratio, size=y_true.shape).astype(np.float32)
        yhat_base_hard = yhat_base_prob.copy()

        with torch.no_grad():
            base_bce = float(
                F.binary_cross_entropy(
                    torch.tensor(yhat_base_prob).clamp(1e-7, 1 - 1e-7),
                    torch.tensor(y_true),
                ).item()
            )
        base_acc = float(binary_cls_metrics(torch.tensor(yhat_base_hard), torch.tensor(y_true), threshold=0.5))

        subject_str = ", ".join(test_subjects)
        model_auroc, model_auprc = _curve_metrics(y_true, y_prob)
        base_auroc, base_auprc = _curve_metrics(y_true, yhat_base_prob)
        op_metrics = compute_fpr_at_target_recall(y_true, y_prob, target_recall=op_target_recall)
        base_op_metrics = compute_fpr_at_target_recall(y_true, yhat_base_prob, target_recall=op_target_recall)

        print(
            f"[Test subjects {subject_str}]  BASE(random p1={pos_ratio:.3f}) "
            f"-> BCE={base_bce:.4f} | ACC={base_acc:.4f} | AUROC={base_auroc:.4f} | AUPRC={base_auprc:.4f}"
        )
        print(
            f"[Test subjects {subject_str}]  SPaRCNet                  "
            f"-> BCE={bce:.4f}  | ACC={acc:.4f} | AUROC={model_auroc:.4f} | AUPRC={model_auprc:.4f}"
        )

        model_report = compute_basic_classification_metrics(y_true, y_prob, thr)
        baseline_report = compute_basic_classification_metrics(y_true, yhat_base_prob, thr)

        model_metrics.append(model_report)
        baseline_metrics.append(baseline_report)
        print(
            "    Metrics -> "
            f"precision={model_report['precision']:.4f} | "
            f"recall={model_report['recall']:.4f} | "
            f"f1={model_report['f1']:.4f} | "
            f"spec={model_report['specificity']:.4f} | "
            f"balanced_acc={model_report['balanced_accuracy']:.4f} | "
            f"auroc={model_auroc:.4f} | "
            f"auprc={model_auprc:.4f}"
        )
        print(
            "    Baseline -> "
            f"precision={baseline_report['precision']:.4f} | "
            f"recall={baseline_report['recall']:.4f} | "
            f"f1={baseline_report['f1']:.4f} | "
            f"spec={baseline_report['specificity']:.4f} | "
            f"balanced_acc={baseline_report['balanced_accuracy']:.4f} | "
            f"auroc={base_auroc:.4f} | "
            f"auprc={base_auprc:.4f}"
        )

        if logger not in (None, False):
            logger.log_metrics(
                {
                    "test/acc": float(acc),
                    "test/bce": float(bce),
                    "baseline/acc": float(base_acc),
                    "baseline/bce": float(base_bce),
                    "baseline/precision": float(baseline_report["precision"]),
                    "baseline/recall": float(baseline_report["recall"]),
                    "baseline/f1": float(baseline_report["f1"]),
                    "baseline/specificity": float(baseline_report["specificity"]),
                    "baseline/balanced_accuracy": float(baseline_report["balanced_accuracy"]),
                    "test/precision": float(model_report["precision"]),
                    "test/recall": float(model_report["recall"]),
                    "test/f1": float(model_report["f1"]),
                    "test/specificity": float(model_report["specificity"]),
                    "test/balanced_accuracy": float(model_report["balanced_accuracy"]),
                    "test/auroc": float(model_auroc),
                    "test/auprc": float(model_auprc),
                    "baseline/auroc": float(base_auroc),
                    "baseline/auprc": float(base_auprc),
                    f"test/fpr_at_recall_{int(round(op_target_recall * 100))}": float(op_metrics["fpr_at_target_recall"]),
                    f"baseline/fpr_at_recall_{int(round(op_target_recall * 100))}": float(
                        base_op_metrics["fpr_at_target_recall"]
                    ),
                },
                step=fold,
            )

        bces.append(bce)
        accs.append(acc)
        base_bces.append(base_bce)
        base_accs.append(base_acc)
        auroc_scores.append(model_auroc)
        auprc_scores.append(model_auprc)
        base_auroc_scores.append(base_auroc)
        base_auprc_scores.append(base_auprc)
        fpr_at_target_scores.append(float(op_metrics["fpr_at_target_recall"]))
        base_fpr_at_target_scores.append(float(base_op_metrics["fpr_at_target_recall"]))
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

        if logger is not None:
            try:
                logger.experiment.finish()
            except Exception:
                pass

    def _mean_std(values):
        arr = np.asarray(values, dtype=np.float32)
        return float(arr.mean()), float(arr.std())

    mb, sb = _mean_std(bces)
    ma, sa = _mean_std(accs)
    bb, sb_b = _mean_std(base_bces)
    ba, sa_b = _mean_std(base_accs)

    print("\n=== Cross-subject averages (mean ± std) ===")
    print(f"BASELINE : BCE={bb:.4f} ± {sb_b:.4f} | ACC={ba:.4f} ± {sa_b:.4f}")
    print(f"SPaRCNet : BCE={mb:.4f} ± {sb:.4f}  | ACC={ma:.4f} ± {sa:.4f}")

    metrics_block = summarize_classification_metrics(
        bces,
        accs,
        base_bces,
        base_accs,
        model_metrics,
        baseline_metrics,
        auroc_scores,
        auprc_scores,
        base_auroc_scores,
        base_auprc_scores,
    )

    def _entry(values):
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
    metrics_path = os.path.join(out_dir, "sparcnet_metrics.yaml")
    with open(metrics_path, "w") as f:
        yaml.safe_dump(metrics_report, f, sort_keys=False)

    metadata_report = {
        "seeds": [int(s) for s in seeds],
        "runs": per_seed_metadata,
    }
    metadata_path = os.path.join(out_dir, "sparcnet_metadata.yaml")
    with open(metadata_path, "w") as f:
        yaml.safe_dump(metadata_report, f, sort_keys=False)

    print(f"Saved per-seed metrics to {metrics_path}")
    print(f"Saved metadata (fold details) to {metadata_path}")


if __name__ == "__main__":
    main()
