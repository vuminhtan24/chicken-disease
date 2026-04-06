"""
predictor.py - Inference trên ảnh mới (1 ảnh hoặc batch)
"""
from typing import Dict, List, Union

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from config import Config
from model import ChickenDiseaseClassifier, ModelFactory


# ─────────────────────────────────────────────────────────────────────────────
# Predictor
# ─────────────────────────────────────────────────────────────────────────────
class Predictor:
    """
    Load model đã train và dự đoán trên ảnh mới.

    Sử dụng:
        predictor = Predictor.from_checkpoint("outputs/checkpoints/best_model.pth", cfg)
        result = predictor.predict("path/to/image.jpg")
        print(result)  # {"class": "Salmonella", "confidence": 0.94, "probs": {...}}
    """

    def __init__(self, model: ChickenDiseaseClassifier, cfg: Config, device: torch.device):
        self.model = model.to(device)
        self.model.eval()
        self.cfg = cfg
        self.device = device
        self.transform = self._build_transform()
        self.idx_to_class = {i: c for i, c in enumerate(cfg.class_names)}

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, cfg: Config) -> "Predictor":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ModelFactory.load_checkpoint(checkpoint_path, cfg, device)
        return cls(model, cfg, device)

    # ── Public ────────────────────────────────────────────────────────────────

    def predict(self, image_input: Union[str, Image.Image]) -> Dict:
        """
        Dự đoán một ảnh.

        Args:
            image_input: đường dẫn file (str) hoặc PIL.Image

        Returns:
            {
                "class": "Salmonella",
                "confidence": 0.94,
                "probs": {"Coccidiosis": 0.02, "Healthy": 0.01, ...}
            }
        """
        image = self._load_image(image_input)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu()

        pred_idx = probs.argmax().item()
        confidence = probs[pred_idx].item()
        class_name = self.idx_to_class[pred_idx]

        return {
            "class": class_name,
            "confidence": round(confidence, 4),
            "probs": {
                self.idx_to_class[i]: round(p.item(), 4)
                for i, p in enumerate(probs)
            },
        }

    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        """Dự đoán nhiều ảnh cùng lúc."""
        return [self.predict(path) for path in image_paths]

    # ── Private ───────────────────────────────────────────────────────────────

    def _load_image(self, image_input: Union[str, Image.Image]) -> Image.Image:
        if isinstance(image_input, str):
            return Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            return image_input.convert("RGB")
        raise TypeError(f"image_input phải là str hoặc PIL.Image, nhận được: {type(image_input)}")

    def _build_transform(self) -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize(self.cfg.img_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
