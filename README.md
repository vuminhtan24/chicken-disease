# 🐔 Chicken Disease Classifier

Phân loại bệnh qua ảnh phân gà bằng **EfficientNet-B0** — pipeline OOP hoàn chỉnh.

## 4 lớp bệnh
| Nhãn | Mô tả |
|---|---|
| `Salmonella` | Bệnh do vi khuẩn Salmonella |
| `Coccidiosis` | Bệnh cầu trùng |
| `New Castle Disease` | Bệnh Newcastle |
| `Healthy` | Gà khỏe mạnh |

---

## Cấu trúc thư mục

```
chicken_disease_classifier/
├── config.py        # Toàn bộ cấu hình
├── dataset.py       # Dataset + DataModule + Augmentation
├── model.py         # EfficientNet-B0 + ModelFactory
├── trainer.py       # Train loop + EarlyStopping + Checkpoint
├── evaluator.py     # Metrics + Confusion Matrix + Plots
├── predictor.py     # Inference ảnh mới
├── main.py          # Entry point (CLI)
└── requirements.txt
```

---

## Cài đặt

```bash
pip install -r requirements.txt
```

---

## Chuẩn bị dữ liệu

```
dataset/
└── images/
    ├── salmo.1558.jpg
    ├── cocci.171.jpg
    └── ...
train_data.csv   # cột: images, label
```

---

## Sử dụng

### Train
```bash
python main.py --mode train --csv train_data.csv --image_dir dataset/images --epochs 30 --batch_size 32
```

### Chỉ đánh giá (sau khi có checkpoint)
```bash
python main.py --mode eval --checkpoint outputs/checkpoints/best_model.pth
```

### Dự đoán ảnh mới
```bash
python main.py --mode predict --image path/to/chicken_poop.jpg --checkpoint outputs/checkpoints/best_model.pth
```

---

## Pipeline chi tiết

```
CSV + Thư mục ảnh
        │
        ▼
  DataModule.setup()
  ├── Đọc CSV, build label map
  ├── Stratified split (Train 75% / Val 15% / Test 10%)
  ├── WeightedRandomSampler (cân bằng class imbalance)
  └── Augmentation (flip, rotate, color jitter)
        │
        ▼
  ModelFactory.create()
  └── EfficientNet-B0 pretrained
      └── Custom head: BN → Dropout → Linear(256) → SiLU → Linear(4)
        │
        ▼
  Trainer.fit()
  ├── Phase 1: Freeze backbone, warm-up 5 epoch
  ├── Phase 2: Unfreeze, fine-tune toàn bộ
  ├── AdamW + CosineAnnealingLR
  ├── CrossEntropy với label smoothing
  ├── Gradient clipping
  └── EarlyStopping + Best model checkpoint
        │
        ▼
  Evaluator.evaluate()
  ├── Accuracy / Precision / Recall / F1 per class
  ├── Confusion Matrix (PNG)
  ├── Training Curves (PNG)
  └── ROC AUC score
        │
        ▼
  Predictor.predict(image)
  └── Trả về: class + confidence + xác suất từng lớp
```

---

## Lý do chọn EfficientNet-B0

| Model | Params | Top-1 Acc (ImageNet) | RAM khi train (batch=32) |
|---|---|---|---|
| EfficientNet-B0 ✅ | 5.3M | 77.7% | ~2 GB |
| MobileNetV3-Small | 2.5M | 67.7% | ~1 GB |
| ResNet-18 | 11.7M | 69.8% | ~3 GB |
| EfficientNet-B3 | 12M | 82.2% | ~5 GB |

**EfficientNet-B0** là điểm cân bằng tốt nhất giữa accuracy và yêu cầu phần cứng.

---

## Điều chỉnh khi RAM thấp

Trong `config.py`:
```python
batch_size = 16     # giảm từ 32
num_workers = 0     # tắt multiprocessing nếu lỗi
```
