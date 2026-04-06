"""
main.py - Entry point: chạy toàn bộ pipeline phân loại bệnh phân gà

Sử dụng:
    python main.py                          # Train từ đầu
    python main.py --mode eval              # Chỉ đánh giá (cần checkpoint)
    python main.py --mode predict --image path/to/image.jpg
"""
import argparse
import sys

import torch

from config import Config
from dataset import DataModule
from evaluator import Evaluator
from model import ModelFactory
from predictor import Predictor
from trainer import Trainer


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────
class Pipeline:
    """
    Điều phối toàn bộ quá trình:
        DataModule → Model → Trainer → Evaluator → Predictor
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Train ─────────────────────────────────────────────────────────────────

    def run_train(self) -> None:
        print("\n[Pipeline] BƯỚC 1/4 — Chuẩn bị dữ liệu")
        dm = DataModule(self.cfg)
        dm.setup()
        train_loader = dm.get_train_loader()
        val_loader = dm.get_val_loader()
        test_loader = dm.get_test_loader()

        # Cập nhật class_names từ DataModule
        self.cfg.class_names = [dm.idx_to_class[i] for i in range(self.cfg.num_classes)]

        print("\n[Pipeline] BƯỚC 2/4 — Khởi tạo Model")
        model = ModelFactory.create(self.cfg)

        # ── Chiến lược: warm-up 5 epoch với backbone freeze ──────────────────
        print("\n[Pipeline] BƯỚC 3/4 — Training")
        print("  Phase 1: Warm-up 5 epoch (backbone freeze)")
        model.freeze_backbone()
        warm_cfg = Config(**{**self.cfg.__dict__, "epochs": 5, "learning_rate": 1e-3})
        warm_trainer = Trainer(warm_cfg, model, train_loader, val_loader)
        warm_trainer.fit()

        print("\n  Phase 2: Fine-tune toàn bộ model")
        model.unfreeze_backbone(unfreeze_last_n_blocks=4)
        # Rebuild optimizer với lr thấp hơn cho backbone
        trainer = Trainer(
            self.cfg, model, train_loader, val_loader,
        )
        history = trainer.fit()

        print("\n[Pipeline] BƯỚC 4/4 — Đánh giá trên tập Test")
        # Load best checkpoint để evaluate
        best_model = ModelFactory.load_checkpoint(
            trainer.checkpoint_path, self.cfg, self.device
        )
        evaluator = Evaluator(
            self.cfg, best_model, test_loader,
            class_names=self.cfg.class_names,
            device=self.device,
        )
        evaluator.evaluate()
        evaluator.plot_training_curves(history.history)

        print("\n[Pipeline] ✓ Hoàn thành! Kết quả lưu tại:", self.cfg.output_dir)

    # ── Eval only ─────────────────────────────────────────────────────────────

    def run_eval(self, checkpoint_path: str) -> None:
        dm = DataModule(self.cfg)
        dm.setup()
        self.cfg.class_names = [dm.idx_to_class[i] for i in range(self.cfg.num_classes)]

        model = ModelFactory.load_checkpoint(checkpoint_path, self.cfg, self.device)
        evaluator = Evaluator(
            self.cfg, model, dm.get_test_loader(),
            class_names=self.cfg.class_names,
            device=self.device,
        )
        evaluator.evaluate()

    # ── Predict ───────────────────────────────────────────────────────────────

    def run_predict(self, image_path: str, checkpoint_path: str) -> None:
        predictor = Predictor.from_checkpoint(checkpoint_path, self.cfg)
        result = predictor.predict(image_path)

        print(f"\n Kết quả phân loại ảnh: {image_path}")
        print(f"  → Bệnh dự đoán : {result['class']}")
        print(f"  → Độ tin cậy   : {result['confidence']*100:.2f}%")
        print("  → Xác suất từng lớp:")
        for cls, prob in sorted(result["probs"].items(), key=lambda x: -x[1]):
            bar = "█" * int(prob * 30)
            print(f"     {cls:<22} {prob*100:5.2f}%  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Chicken Disease Classifier")
    parser.add_argument(
        "--mode", choices=["train", "eval", "predict"], default="train",
        help="Chế độ chạy: train | eval | predict"
    )
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn ảnh (dùng khi mode=predict)")
    parser.add_argument(
        "--checkpoint", type=str,
        default="outputs/checkpoints/best_model.pth",
        help="Đường dẫn checkpoint (dùng khi mode=eval hoặc predict)"
    )
    # Override config từ CLI
    parser.add_argument("--csv", type=str, default="train_data.csv")
    parser.add_argument("--image_dir", type=str, default="dataset/images")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = Config(
        csv_path=args.csv,
        image_dir=args.image_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )

    pipeline = Pipeline(cfg)

    if args.mode == "train":
        pipeline.run_train()

    elif args.mode == "eval":
        pipeline.run_eval(args.checkpoint)

    elif args.mode == "predict":
        if not args.image:
            print("[Lỗi] Cần truyền --image khi mode=predict")
            sys.exit(1)
        pipeline.run_predict(args.image, args.checkpoint)


if __name__ == "__main__":
    main()
