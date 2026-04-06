"""
dataset.py - Dataset và DataModule cho pipeline phân loại bệnh phân gà
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from config import Config


# ─────────────────────────────────────────────────────────────────────────────
# ChickenDiseaseDataset
# ─────────────────────────────────────────────────────────────────────────────
class ChickenDiseaseDataset(Dataset):
    """Dataset đọc ảnh từ thư mục theo danh sách trong CSV."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        image_col: str,
        label_col: str,
        class_to_idx: Dict[str, int],
        transform: Optional[transforms.Compose] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.image_col = image_col
        self.label_col = label_col
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_dir, row[self.image_col])

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[row[self.label_col]]
        return image, label

    def get_labels(self) -> List[int]:
        """Trả về danh sách nhãn số (dùng cho WeightedSampler)."""
        return [self.class_to_idx[lbl] for lbl in self.df[self.label_col]]


# ─────────────────────────────────────────────────────────────────────────────
# TransformBuilder
# ─────────────────────────────────────────────────────────────────────────────
class TransformBuilder:
    """Xây dựng transform cho train / val / test."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def build_train(self) -> transforms.Compose:
        aug_list = [
            transforms.Resize(self.cfg.img_size),
        ]
        if self.cfg.use_augmentation:
            aug_list += [
                transforms.RandomHorizontalFlip(p=self.cfg.horizontal_flip_p),
                transforms.RandomVerticalFlip(p=self.cfg.vertical_flip_p),
                transforms.RandomRotation(degrees=self.cfg.rotation_degrees),
                transforms.ColorJitter(
                    brightness=self.cfg.color_jitter_brightness,
                    contrast=self.cfg.color_jitter_contrast,
                ),
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            ]
        aug_list += [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
        return transforms.Compose(aug_list)

    def build_eval(self) -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize(self.cfg.img_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])


# ─────────────────────────────────────────────────────────────────────────────
# DataModule
# ─────────────────────────────────────────────────────────────────────────────
class DataModule:
    """
    Quản lý toàn bộ quá trình load, split, và tạo DataLoader.

    Sử dụng:
        dm = DataModule(cfg)
        dm.setup()
        train_loader = dm.get_train_loader()
        val_loader   = dm.get_val_loader()
        test_loader  = dm.get_test_loader()
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}
        self._train_dataset: Optional[ChickenDiseaseDataset] = None
        self._val_dataset: Optional[ChickenDiseaseDataset] = None
        self._test_dataset: Optional[ChickenDiseaseDataset] = None

    # ── Public ────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """Đọc CSV, split, build dataset."""
        df = self._load_csv()
        self._build_label_maps(df)
        train_df, val_df, test_df = self._split(df)
        self._log_split_info(train_df, val_df, test_df)

        transform_builder = TransformBuilder(self.cfg)
        train_tf = transform_builder.build_train()
        eval_tf = transform_builder.build_eval()

        common_kwargs = dict(
            image_dir=self.cfg.image_dir,
            image_col=self.cfg.image_col,
            label_col=self.cfg.label_col,
            class_to_idx=self.class_to_idx,
        )
        self._train_dataset = ChickenDiseaseDataset(train_df, transform=train_tf, **common_kwargs)
        self._val_dataset = ChickenDiseaseDataset(val_df, transform=eval_tf, **common_kwargs)
        self._test_dataset = ChickenDiseaseDataset(test_df, transform=eval_tf, **common_kwargs)

    def get_train_loader(self) -> DataLoader:
        sampler = self._make_weighted_sampler(self._train_dataset)
        return DataLoader(
            self._train_dataset,
            batch_size=self.cfg.batch_size,
            sampler=sampler,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
        )

    def get_val_loader(self) -> DataLoader:
        return DataLoader(
            self._val_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
        )

    def get_test_loader(self) -> DataLoader:
        return DataLoader(
            self._test_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
        )

    # ── Private ───────────────────────────────────────────────────────────────

    def _load_csv(self) -> pd.DataFrame:
        df = pd.read_csv(self.cfg.csv_path)
        assert self.cfg.image_col in df.columns, f"Thiếu cột: {self.cfg.image_col}"
        assert self.cfg.label_col in df.columns, f"Thiếu cột: {self.cfg.label_col}"
        print(f"[DataModule] Đọc CSV: {len(df)} mẫu")
        print(f"[DataModule] Phân bố nhãn:\n{df[self.cfg.label_col].value_counts().to_string()}\n")

        # ── Tự động tìm thư mục ảnh nếu image_dir không đúng ──────────────────
        self.cfg.image_dir = self._resolve_image_dir(
            self.cfg.image_dir, df[self.cfg.image_col].iloc[0]
        )
        return df

    def _resolve_image_dir(self, image_dir: str, sample_filename: str) -> str:
        """
        Kiểm tra image_dir có hợp lệ không.
        Nếu không, tự động tìm thư mục chứa file mẫu trong cây thư mục hiện tại.
        """
        import pathlib

        # Thử path được cấu hình trước
        candidate = os.path.join(image_dir, sample_filename)
        if os.path.isfile(candidate):
            print(f"[DataModule] Thư mục ảnh: {image_dir}")
            return image_dir

        # Tìm kiếm đệ quy từ thư mục hiện tại
        print(f"[DataModule] Không tìm thấy ảnh tại '{image_dir}', đang tự tìm...")
        for root, dirs, files in os.walk("."):
            # Bỏ qua thư mục ẩn
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            if sample_filename in files:
                resolved = os.path.abspath(root)
                print(f"[DataModule] ✓ Tìm thấy ảnh tại: {resolved}")
                return resolved

        # Không tìm thấy — thông báo rõ ràng
        raise FileNotFoundError(
            f"\n[DataModule] Không tìm thấy file ảnh '{sample_filename}' trong bất kỳ thư mục nào.\n"
            f"  • Hãy đặt đúng 'image_dir' trong Config trỏ tới thư mục chứa ảnh.\n"
            f"  • Hoặc chạy: python main.py --image_dir /đường/dẫn/đúng/tới/ảnh\n"
            f"  • Ví dụ cấu trúc đúng:\n"
            f"      dataset/images/\n"
            f"        ├── salmo.1558.jpg\n"
            f"        ├── cocci.171.jpg\n"
            f"        └── ...\n"
        )

    def _build_label_maps(self, df: pd.DataFrame) -> None:
        classes = self.cfg.class_names or sorted(df[self.cfg.label_col].unique().tolist())
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}

    def _split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_df, test_df = train_test_split(
            df,
            test_size=self.cfg.test_split,
            stratify=df[self.cfg.label_col],
            random_state=self.cfg.random_seed,
        )
        val_size_adjusted = self.cfg.val_split / (1 - self.cfg.test_split)
        train_df, val_df = train_test_split(
            train_df,
            test_size=val_size_adjusted,
            stratify=train_df[self.cfg.label_col],
            random_state=self.cfg.random_seed,
        )
        return train_df, val_df, test_df

    def _make_weighted_sampler(self, dataset: ChickenDiseaseDataset) -> WeightedRandomSampler:
        """Cân bằng class imbalance bằng WeightedRandomSampler."""
        labels = dataset.get_labels()
        class_counts = np.bincount(labels)
        class_weights = 1.0 / (class_counts + 1e-6)
        sample_weights = [class_weights[lbl] for lbl in labels]
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

    @staticmethod
    def _log_split_info(train_df, val_df, test_df) -> None:
        print(f"[DataModule] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}\n")