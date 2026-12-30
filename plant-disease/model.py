"""The leaf model that train.py made."""
import json
import threading
from pathlib import Path

from fastapi import HTTPException
from PIL import Image

HERE = Path(__file__).parent
WEIGHTS = HERE / "weights" / "best.pt"
RESULTS = HERE / "weights" / "results.json"          # the score limit and the test numbers, also from train.py

loaded = {}
model_lock = threading.Lock()


def training_results() -> dict:
    try:
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_model():
    if "model" not in loaded:
        if not WEIGHTS.exists():
            raise HTTPException(503, "The trained weights are missing. Run train.py on a GPU first, see the README.")
        try:
            from ultralytics import YOLO
        except ImportError:
            raise HTTPException(503, "The YOLO library is not installed. Run: pip install -r requirements.txt")
        loaded["model"] = YOLO(str(WEIGHTS))
    return loaded["model"]


def score_leaf(image: Image.Image) -> dict[str, float]:
    """One score for each of the 38 classes. All scores together are 1."""
    with model_lock:
        result = load_model().predict(image, imgsz=training_results().get("image_size", 224), verbose=False)[0]
    return {result.names[number]: score for number, score in enumerate(result.probs.data.tolist())}
