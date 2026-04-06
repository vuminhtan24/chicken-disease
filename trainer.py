"""
trainer.py - Vòng lặp train/val với Early Stopping, Scheduler, và Logging
"""
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader

from config import Config
from model import ChickenDiseaseClassifier


# ─────────────────────────────────────────────────────────────────────────────
# EarlyStopping
# ─────────────────────────────────────────────────────────────────────────────
class EarlyStopping:
    """Dừng sớm khi val_loss không cải thiện sau `patience` epoch."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ─────────────────────────────────────────────────────────────────────────────
# MetricTracker
# ─────────────────────────────────────────────────────────────────────────────
class MetricTracker:
    """Theo dõi và lưu metrics theo epoch."""

    def __init__(self):
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
            "lr": [],
        }

    def update(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if key in self.history:
                self.history[key].append(value)

    def save(self, path: str) -> None:
        import json
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"[Trainer] Lịch sử metrics đã lưu → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────
class Trainer:
    """
    Quản lý toàn bộ quá trình train với:
    - AdamW optimizer
    - CosineAnnealing / StepLR scheduler
    - Label smoothing loss
    - Early stopping
    - Best model checkpointing
    - Gradient clipping
    """

    def __init__(
        self,
        cfg: Config,
        model: ChickenDiseaseClassifier,
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_weights: Optional[torch.Tensor] = None,
    ):
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = self._get_device()
        self.model.to(self.device)

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.criterion = self._build_criterion(class_weights)
        self.early_stopping = EarlyStopping(patience=cfg.patience)
        self.tracker = MetricTracker()

        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.checkpoint_path = os.path.join(cfg.output_dir, "checkpoints", "best_model.pth")

    # ── Public ────────────────────────────────────────────────────────────────

    def fit(self) -> MetricTracker:
        """Chạy toàn bộ vòng lặp train."""
        print(f"\n{'='*60}")
        print(f"  BẮT ĐẦU TRAINING — Device: {self.device}")
        print(f"  Model: {self.cfg.model_name} | Epochs: {self.cfg.epochs}")
        print(f"{'='*60}\n")

        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.time()

            train_loss, train_acc = self._train_epoch()
            val_loss, val_acc = self._val_epoch()

            lr = self.optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0

            self.tracker.update(
                train_loss=train_loss, train_acc=train_acc,
                val_loss=val_loss, val_acc=val_acc, lr=lr,
            )

            print(
                f"Epoch [{epoch:02d}/{self.cfg.epochs}] "
                f"| Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% "
                f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% "
                f"| LR: {lr:.2e} | {elapsed:.1f}s"
            )

            # Lưu best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self._save_checkpoint(epoch, val_loss, val_acc)
                print(f"  ✓ Best model cập nhật (Val Acc: {val_acc:.2f}%)")

            # Scheduler step
            if self.scheduler:
                self.scheduler.step()

            # Early stopping
            if self.early_stopping(val_loss):
                print(f"\n[Trainer] Early stopping tại epoch {epoch}.")
                break

        print(f"\n[Trainer] Training xong! Best Val Acc: {self.best_val_acc:.2f}% (Epoch {self.best_epoch})")
        log_path = os.path.join(self.cfg.output_dir, "logs", "training_history.json")
        self.tracker.save(log_path)
        return self.tracker

    # ── Private ───────────────────────────────────────────────────────────────

    def _train_epoch(self) -> Tuple[float, float]:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()

            # Gradient clipping — tránh exploding gradient
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return total_loss / total, 100.0 * correct / total

    @torch.no_grad()
    def _val_epoch(self) -> Tuple[float, float]:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in self.val_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return total_loss / total, 100.0 * correct / total

    def _save_checkpoint(self, epoch: int, val_loss: float, val_acc: float) -> None:
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "config": self.cfg.__dict__,
        }, self.checkpoint_path)

    def _build_optimizer(self) -> AdamW:
        return AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )

    def _build_scheduler(self):
        if self.cfg.scheduler == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=self.cfg.epochs, eta_min=1e-6)
        elif self.cfg.scheduler == "step":
            return StepLR(self.optimizer, step_size=self.cfg.step_size, gamma=self.cfg.gamma)
        return None

    def _build_criterion(self, class_weights: Optional[torch.Tensor]) -> nn.Module:
        """CrossEntropy với label smoothing — giảm overfitting."""
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    @staticmethod
    def _get_device() -> torch.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"[Trainer] Sử dụng GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cpu")
            print("[Trainer] Không có GPU, sử dụng CPU.")
        return device
