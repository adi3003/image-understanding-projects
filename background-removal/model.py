"""The two models that find the main object of a photo. They are downloaded on first use and run without a GPU."""
import hashlib
import os
import threading
import urllib.request
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image

from cutout import model_input, to_mask

MODEL_DIR = Path(__file__).parent / "models"         # not part of the repository
DOWNLOADS = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"

# One model is small and quick, the other is large and careful with hair, wheels and thin parts.
MODELS = {
    # U²-Net small, Apache-2.0
    "quick": {"file": "u2netp.onnx", "size": 320, "md5": "8e83ca70e441ab06c318d82300c84806", "sigmoid": False},
    # BiRefNet lite, MIT
    "best": {"file": "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx", "size": 1024, "md5": "4fab47adc4ff364be1713e97b7e66334", "sigmoid": True},
}

loaded = {}
model_lock = threading.Lock()


def get_model_file(name: str) -> Path:
    """Download the model once and check that the file is complete and the expected one."""
    path = MODEL_DIR / MODELS[name]["file"]
    if path.exists():
        return path
    MODEL_DIR.mkdir(exist_ok=True)
    part = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(DOWNLOADS + path.name, timeout=60) as reply, open(part, "wb") as file:
            digest = hashlib.md5()
            while block := reply.read(1 << 20):
                file.write(block)
                digest.update(block)
    except OSError as error:
        print(f"Could not download {path.name}: {error}")
        raise HTTPException(503, "Could not download the model. Check your internet connection.")
    if digest.hexdigest() != MODELS[name]["md5"]:
        part.unlink()
        raise HTTPException(503, "The downloaded model is not complete. Please try again.")
    os.replace(part, path)
    return path


def load_model(name: str):
    if name not in loaded:
        try:
            import onnxruntime
        except ImportError:
            raise HTTPException(503, "ONNX Runtime is not installed. Run: pip install -r requirements.txt")
        file = get_model_file(name)
        loaded.clear()               # keep only one model in memory
        loaded[name] = onnxruntime.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    return loaded[name]


def find_object(image: Image.Image, name: str) -> np.ndarray:
    """Ask the model which pixels belong to the main object."""
    with model_lock:
        session = load_model(name)
        answers = session.run(None, {session.get_inputs()[0].name: model_input(image, MODELS[name]["size"])})
    return to_mask(answers[0], image.width, image.height, MODELS[name]["sigmoid"])
