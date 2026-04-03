# tasks/cbramod_finetune_module.py
from __future__ import annotations

from typing import Dict, Literal, Optional

import pytorch_lightning as pl
import torch
from torch import nn

from utils.losses import BinaryFocalLoss
from utils.metrics import binary_cls_metrics


class CBraModFinetuneModule(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 1e-4,
        weight_decay: float = 5e-2,
        backbone_lr_scale: float = 1.0,
        task: Literal["cls", "reg"] = "cls",
        cls_threshold: float = 0.5,
        scheduler_cfg: Optional[dict] = None,
        loss_cfg: Optional[Dict] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.backbone_lr_scale = float(backbone_lr_scale)
        self.task = str(task)
        self.cls_threshold = float(cls_threshold)
        self.scheduler_cfg = scheduler_cfg or {}
        self.loss_cfg = loss_cfg or {"type": "bce"}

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
                "backbone_lr_scale": self.backbone_lr_scale,
                "task": self.task,
                "cls_threshold": self.cls_threshold,
                "scheduler_cfg": self.scheduler_cfg,
                "loss_cfg": self.loss_cfg,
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

    def on_fit_start(self) -> None:
        if self.task == "cls":
            self.criterion = self._build_cls_loss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

    def on_test_epoch_start(self):
        self._test_y = []
        self._test_yhat = []

    def test_step(self, batch, batch_idx: int):
        loss, pred, target = self._shared(batch, "test")
        self._test_y.append(target.detach().cpu())
        self._test_yhat.append(pred.detach().cpu())
        return loss

    def on_test_epoch_end(self):
        if self._test_y:
            self.test_Y_true = torch.vstack(self._test_y)
            self.test_Y_pred = torch.vstack(self._test_yhat)
        self._test_y, self._test_yhat = [], []

    def configure_optimizers(self):
        param_groups = []
        backbone_params = list(getattr(self.model, "backbone", nn.Module()).parameters())
        backbone_params = [p for p in backbone_params if p.requires_grad]
        if backbone_params:
            param_groups.append(
                {"params": backbone_params, "lr": self.lr * self.backbone_lr_scale}
            )

        head_params = list(getattr(self.model, "head", nn.Module()).parameters())
        head_params = [p for p in head_params if p.requires_grad]
        if head_params:
            param_groups.append({"params": head_params, "lr": self.lr})

        if not param_groups:
            param_groups.append({"params": self.parameters(), "lr": self.lr})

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

        return optimizer
