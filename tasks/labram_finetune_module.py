# tasks/labram_finetune_module.py
from __future__ import annotations

from typing import Dict, Literal, Optional

import pytorch_lightning as pl
import torch
from torch import nn

from utils.losses import BinaryFocalLoss
from utils.metrics import binary_cls_metrics
from utils.layer_decay import LayerDecayValueAssigner, build_layer_decay_optimizer_groups


class LaBraMFinetuneModule(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 1e-4,
        weight_decay: float = 5e-2,
        task: Literal["cls", "reg"] = "cls",
        cls_threshold: float = 0.5,
        scheduler_cfg: Optional[dict] = None,
        loss_cfg: Optional[Dict] = None,
        layer_decay: Optional[float] = None,
        backbone_lr_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.task = str(task)
        self.cls_threshold = float(cls_threshold)
        self.scheduler_cfg = scheduler_cfg or {}
        self.loss_cfg = loss_cfg or {"type": "bce"}
        self.layer_decay = float(layer_decay) if layer_decay else None
        self.backbone_lr_scale = float(backbone_lr_scale)

        if self.task == "cls":
            self.criterion = self._build_cls_loss()
        elif self.task == "reg":
            self.criterion = nn.MSELoss()
        else:
            raise ValueError("task must be 'cls' or 'reg'.")

        self.save_hyperparameters(
            {
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "task": self.task,
                "cls_threshold": self.cls_threshold,
                "scheduler_cfg": self.scheduler_cfg,
                "loss_cfg": self.loss_cfg,
                "layer_decay": self.layer_decay,
                "backbone_lr_scale": self.backbone_lr_scale,
            },
            ignore=["model"],
        )

    def _build_cls_loss(self) -> nn.Module:
        loss_type = str(self.loss_cfg.get("type", "bce")).lower()
        if loss_type == "focal":
            gamma = float(self.loss_cfg.get("gamma", 2.0))
            alpha = self.loss_cfg.get("alpha")
            alpha = None if alpha is None else float(alpha)
            return BinaryFocalLoss(gamma=gamma, alpha=alpha)

        return nn.BCEWithLogitsLoss()

    def on_fit_start(self) -> None:  # type: ignore[override]
        if self.task == "cls":
            self.criterion = self._build_cls_loss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.model(x)

    def _shared(self, batch, stage: str):
        x, y, _ = batch
        logits = self.model(x)
        if self.task == "cls":
            y = y.view_as(logits)
            loss = self.criterion(logits, y)
            probs = torch.sigmoid(logits)
            acc = binary_cls_metrics(probs.detach(), y.detach(), threshold=self.cls_threshold)
            self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, batch_size=x.size(0))
            self.log(f"{stage}_acc", acc, prog_bar=True, on_epoch=True, batch_size=x.size(0))
            return loss, probs, y
        loss = self.criterion(logits, y)
        self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, batch_size=x.size(0))
        return loss, logits, y

    def training_step(self, batch, batch_idx: int):
        loss, _, _ = self._shared(batch, "train")
        return loss

    def validation_step(self, batch, batch_idx: int):
        self._shared(batch, "val")

    def on_test_epoch_start(self):  # type: ignore[override]
        self._test_y = []
        self._test_yhat = []

    def test_step(self, batch, batch_idx: int):
        loss, pred, target = self._shared(batch, "test")
        self._test_y.append(target.detach().cpu())
        self._test_yhat.append(pred.detach().cpu())
        return loss

    def on_test_epoch_end(self):  # type: ignore[override]
        if self._test_y:
            self.test_Y_true = torch.vstack(self._test_y)
            self.test_Y_pred = torch.vstack(self._test_yhat)
        self._test_y, self._test_yhat = [], []

    def configure_optimizers(self):
        if self.layer_decay is not None and 0.0 < self.layer_decay < 1.0:
            if not hasattr(self.model, "backbone"):
                raise ValueError("Layer decay requires the model to expose a backbone.")
            backbone = self.model.backbone
            num_layers = getattr(backbone, "get_num_layers", lambda: 0)()
            values = [
                self.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2)
            ]
            assigner = LayerDecayValueAssigner(values)
            skip = set()
            if hasattr(self.model, "no_weight_decay"):
                skip.update(self.model.no_weight_decay())
            if hasattr(backbone, "no_weight_decay"):
                skip.update(backbone.no_weight_decay())
            param_groups = build_layer_decay_optimizer_groups(
                self,
                weight_decay=self.weight_decay,
                skip_list=skip,
                assigner=assigner,
            )
            for group in param_groups:
                group["lr"] = group.get("lr", self.lr) * self.backbone_lr_scale
        else:
            backbone = getattr(self.model, "backbone", None)
            head = getattr(self.model, "custom_head", None) or getattr(self.model, "head", None)
            param_groups = []
            if backbone is not None:
                backbone_params = [p for p in backbone.parameters() if p.requires_grad]
                if backbone_params:
                    param_groups.append({"params": backbone_params, "lr": self.lr * self.backbone_lr_scale})
            if head is not None:
                head_params = [p for p in head.parameters() if p.requires_grad]
                if head_params:
                    param_groups.append({"params": head_params, "lr": self.lr})
            if not param_groups:
                param_groups = [{"params": self.parameters(), "lr": self.lr}]

        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        if not self.scheduler_cfg:
            return optimizer

        sched_type = str(self.scheduler_cfg.get("type", "cosine")).lower()
        if sched_type == "cosine":
            cycle_epochs = self.scheduler_cfg.get("cycle_epochs")
            if cycle_epochs is None:
                cycle_epochs = getattr(self.trainer, "max_epochs", 1)
            cycle_epochs = max(int(cycle_epochs), 1)
            eta_min = float(self.scheduler_cfg.get("min_lr", 0.0))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cycle_epochs,
                eta_min=eta_min,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        if sched_type == "cosine_warmup":
            warmup_epochs = int(self.scheduler_cfg.get("warmup_epochs", 0))
            cycle_epochs = self.scheduler_cfg.get("cycle_epochs")
            if cycle_epochs is None:
                cycle_epochs = getattr(self.trainer, "max_epochs", 1)
            cycle_epochs = max(int(cycle_epochs), 1)
            eta_min = float(self.scheduler_cfg.get("min_lr", 0.0))
            main_t_max = max(cycle_epochs - warmup_epochs, 1)
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=main_t_max,
                eta_min=eta_min,
            )
            if warmup_epochs > 0:
                start_factor = float(
                    self.scheduler_cfg.get(
                        "warmup_start_factor",
                        max(1e-3, eta_min / max(self.lr, 1e-8)),
                    )
                )
                warmup = torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=start_factor,
                    total_iters=warmup_epochs,
                )
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[warmup, cosine],
                    milestones=[warmup_epochs],
                )
            else:
                scheduler = cosine
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return optimizer
