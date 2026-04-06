"""
evaluator.py - Đánh giá model trên tập test với đầy đủ metrics và biểu đồ
"""
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from config import Config
from model import ChickenDiseaseClassifier


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────────────────────────────────────
class Evaluator:
    """
    Đánh giá model trên tập test:
    - Accuracy, Precision, Recall, F1 per class
    - Confusion Matrix (hình ảnh)
    - Training curves (loss + accuracy)
    - ROC AUC score
    """

    def __init__(
        self,
        cfg: Config,
        model: ChickenDiseaseClassifier,
        test_loader: DataLoader,
        class_names: List[str],
        device: torch.device,
    ):
        self.cfg = cfg
        self.model = model
        self.test_loader = test_loader
        self.class_names = class_names
        self.device = device
        self.model.to(device)

    # ── Public ────────────────────────────────────────────────────────────────

    def evaluate(self) -> Dict:
        """Chạy inference và tính toàn bộ metrics."""
        all_preds, all_labels, all_probs = self._run_inference()

        print("\n" + "="*60)
        print("  KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST")
        print("="*60)

        # Classification report
        report = classification_report(
            all_labels, all_preds,
            target_names=self.class_names,
            digits=4,
        )
        print(report)

        # AUC nếu multi-class
        try:
            auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
            print(f"ROC AUC (macro, OvR): {auc:.4f}")
        except Exception:
            auc = None

        # Vẽ biểu đồ
        self.plot_confusion_matrix(all_labels, all_preds)

        return {
            "report": report,
            "auc": auc,
            "predictions": all_preds,
            "labels": all_labels,
        }

    def plot_confusion_matrix(self, labels: np.ndarray, preds: np.ndarray) -> None:
        cm = confusion_matrix(labels, preds)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm_pct, interpolation="nearest", cmap=plt.cm.Blues)
        plt.colorbar(im, ax=ax, label="% (theo hàng)")

        n = len(self.class_names)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(self.class_names, rotation=30, ha="right")
        ax.set_yticklabels(self.class_names)

        thresh = cm_pct.max() / 2
        for i in range(n):
            for j in range(n):
                ax.text(
                    j, i,
                    f"{cm[i,j]}\n({cm_pct[i,j]:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm_pct[i, j] > thresh else "black",
                    fontsize=9,
                )

        ax.set_ylabel("Nhãn thật", fontsize=12)
        ax.set_xlabel("Nhãn dự đoán", fontsize=12)
        ax.set_title("Confusion Matrix — Phân loại bệnh phân gà", fontsize=13, fontweight="bold")
        plt.tight_layout()

        save_path = os.path.join(self.cfg.output_dir, "plots", "confusion_matrix.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[Evaluator] Confusion matrix đã lưu → {save_path}")

    def plot_training_curves(self, history: Dict) -> None:
        """Vẽ loss và accuracy qua các epoch."""
        epochs = range(1, len(history["train_loss"]) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Loss
        axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#2196F3")
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#FF5722")
        axes[0].set_title("Loss theo Epoch")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Accuracy
        axes[1].plot(epochs, history["train_acc"], label="Train Acc", color="#4CAF50")
        axes[1].plot(epochs, history["val_acc"], label="Val Acc", color="#FF9800")
        axes[1].set_title("Accuracy theo Epoch")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.suptitle("Training Curves — Chicken Disease Classifier", fontweight="bold")
        plt.tight_layout()

        save_path = os.path.join(self.cfg.output_dir, "plots", "training_curves.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[Evaluator] Training curves đã lưu → {save_path}")

    # ── Private ───────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run_inference(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []

        for images, labels in self.test_loader:
            images = images.to(self.device)
            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)

        return np.array(all_preds), np.array(all_labels), np.array(all_probs)
