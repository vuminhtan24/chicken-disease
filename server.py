"""
server.py - FastAPI backend cho Chicken Disease Classifier

Cài đặt:
    pip install fastapi uvicorn python-multipart

Chạy:
    uvicorn server:app --reload --port 8000
    → Mở http://localhost:8000
"""
import io
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

from config import Config
from model import ModelFactory

# ─────────────────────────────────────────────────────────────────────────────
# Khởi tạo app & load model
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Chicken Disease Classifier", version="1.0")

CHECKPOINT_PATH = "outputs/checkpoints/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_INFO = {
    "Coccidiosis": {
        "vi": "Bệnh Cầu Trùng",
        "desc": "Do ký sinh trùng Eimeria. Phân nâu đỏ hoặc lẫn máu. Dùng thuốc kháng cầu trùng.",
        "color": "#ef4444",
        "severity": "medium",
    },
    "Healthy": {
        "vi": "Gà Khỏe Mạnh",
        "desc": "Không có dấu hiệu bệnh. Duy trì điều kiện chăn nuôi tốt.",
        "color": "#22c55e",
        "severity": "none",
    },
    "New Castle Disease": {
        "vi": "Bệnh Newcastle",
        "desc": "Virus nguy hiểm, lây nhanh. Cách ly ngay và báo thú y.",
        "color": "#f97316",
        "severity": "high",
    },
    "Salmonella": {
        "vi": "Bệnh Salmonella",
        "desc": "Vi khuẩn Salmonella. Phân xanh/vàng. Điều trị kháng sinh theo thú y.",
        "color": "#eab308",
        "severity": "medium",
    },
}

# Load model một lần khi server khởi động
cfg = Config()
model = None

@app.on_event("startup")
async def startup():
    global model
    if not os.path.exists(CHECKPOINT_PATH):
        raise RuntimeError(f"Không tìm thấy checkpoint: {CHECKPOINT_PATH}")
    model = ModelFactory.load_checkpoint(CHECKPOINT_PATH, cfg, DEVICE)
    model.eval()
    print(f"[Server] Model sẵn sàng trên {DEVICE}")

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ─────────────────────────────────────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {"status": "ok", "device": str(DEVICE)}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    # Validate file
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File phải là ảnh (jpg, png, ...)")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Không thể đọc ảnh")

    # Inference
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    idx_to_class = {i: c for i, c in enumerate(cfg.class_names)}
    results = {idx_to_class[i]: round(p, 4) for i, p in enumerate(probs)}
    pred_class = max(results, key=results.get)
    confidence = results[pred_class]

    return JSONResponse({
        "prediction": pred_class,
        "confidence": confidence,
        "probabilities": results,
        "info": CLASS_INFO.get(pred_class, {}),
    })

# Serve frontend HTML
@app.get("/")
async def index():
    return FileResponse("static/index.html")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")