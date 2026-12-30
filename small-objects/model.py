"""The YOLO model that finds vehicles in photos taken from above. It gives turned boxes."""
import threading
from pathlib import Path

from fastapi import HTTPException
from PIL import Image

MODEL_DIR = Path(__file__).parent / "models"         # filled on first use, not part of the repository
MODEL_NAME = "yolo26s-obb.pt"
MODEL_SIZE = 1024                    # the model always sees a picture of this many pixels per side
VEHICLES = {"small vehicle": "small", "large vehicle": "large"}

loaded = {}
model_lock = threading.Lock()


def load_model():
    """Load the model once. Ultralytics downloads the weights if they are missing."""
    if "model" not in loaded:
        try:
            from ultralytics import YOLO
        except ImportError:
            raise HTTPException(503, "The YOLO library is not installed. Run: pip install -r requirements.txt")
        MODEL_DIR.mkdir(exist_ok=True)
        try:
            loaded["model"] = YOLO(str(MODEL_DIR / MODEL_NAME))
        except Exception as error:
            print(f"Could not load {MODEL_NAME}: {error}")
            raise HTTPException(503, "Could not get the model weights. Check your internet connection.")
    return loaded["model"]


def find_vehicles(picture: Image.Image, confidence: float) -> list[dict]:
    """Search one picture. The corners are pixels of this picture."""
    with model_lock:
        result = load_model().predict(picture, conf=confidence, imgsz=MODEL_SIZE, max_det=1000, verbose=False)[0]
    boxes = result.obb
    return [
        {"label": VEHICLES[result.names[int(label)]], "score": round(score, 3), "corners": corners}
        for corners, score, label in zip(boxes.xyxyxyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        if result.names[int(label)] in VEHICLES
    ]
