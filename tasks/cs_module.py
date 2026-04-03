# tasks/cs_module.py
from __future__ import annotations

from typing import Dict, Optional

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import nn

from utils.losses import BinaryFocalLoss
from utils.metrics import binary_cls_metrics


class CSDownstreamModule(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        task: str = "reg",
        cls_threshold: float = 0.5,
        loss_cfg: Optional[Dict] = None,
        scheduler_cfg: Optional[Dict] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.task = str(task)
        self.cls_threshold = float(cls_threshold)
        self.loss_cfg = loss_cfg or {"type": "bce"}
        self.scheduler_cfg = scheduler_cfg or {}

        if self.task == "reg":
            self.criterion = nn.L1Loss()
        elif self.task == "cls":
            self.criterion = self._build_cls_loss()
        else:
            raise ValueError("task must be 'reg' or 'cls'.")

        self.save_hyperparameters(
            {
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "task": self.task,
                "cls_threshold": self.cls_threshold,
                "loss_cfg": self.loss_cfg,
                "scheduler_cfg": self.scheduler_cfg,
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

    def _shared_step(self, batch, stage: str):
        x, y, _ = batch
        logits = self(x)

        if self.task == "reg":
            loss = self.criterion(logits, y)
            self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, batch_size=x.size(0))
            self.log(f"{stage}_mae", F.l1_loss(logits, y), prog_bar=True, on_epoch=True, batch_size=x.size(0))
            self.log(f"{stage}_mse", F.mse_loss(logits, y), on_epoch=True, batch_size=x.size(0))
            return loss, logits, y

        if y.dim() == 1:
            y = y.unsqueeze(1)
        y = y.float()
        loss = self.criterion(logits, y)
        probs = torch.sigmoid(logits)
        self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, batch_size=x.size(0))

        acc = binary_cls_metrics(probs.detach(), y.detach(), threshold=self.cls_threshold)
        self.log(f"{stage}_acc", acc, prog_bar=True, on_epoch=True, batch_size=x.size(0))
        return loss, probs, y

    def training_step(self, batch, idx):
        loss, _, _ = self._shared_step(batch, "train")
        return loss

    def validation_step(self, batch, idx):
        loss, _, _ = self._shared_step(batch, "val")
        return loss

    def on_test_epoch_start(self):
        self._test_y = []
        self._test_yhat = []

    def test_step(self, batch, idx):
        loss, y_hat, y = self._shared_step(batch, "test")
        self._test_y.append(y.detach().cpu())
        self._test_yhat.append(y_hat.detach().cpu())
        return loss

    def on_test_epoch_end(self):
        if self._test_y:
            self.test_Y_true = torch.vstack(self._test_y)
            self.test_Y_pred = torch.vstack(self._test_yhat)
        self._test_y, self._test_yhat = [], []

    def configure_optimizers(self):
        custom = getattr(self, "custom_optimizer", None)
        if isinstance(custom, torch.optim.Optimizer):
            return custom
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        if not self.scheduler_cfg:
            return opt

        sched_type = str(self.scheduler_cfg.get("type", "cosine")).lower()
        if sched_type == "cosine":
            cycle_epochs = self.scheduler_cfg.get("cycle_epochs")
            if cycle_epochs is None:
                cycle_epochs = getattr(self.trainer, "max_epochs", 1)
            cycle_epochs = max(int(cycle_epochs), 1)
            eta_min = float(self.scheduler_cfg.get("min_lr", 0.0))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt,
                T_max=cycle_epochs,
                eta_min=eta_min,
            )
            return {
                "optimizer": opt,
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
                opt,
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
                    opt,
                    start_factor=start_factor,
                    total_iters=warmup_epochs,
                )
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    opt,
                    schedulers=[warmup, cosine],
                    milestones=[warmup_epochs],
                )
            else:
                scheduler = cosine
            return {
                "optimizer": opt,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        return opt
