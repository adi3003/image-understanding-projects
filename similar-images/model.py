"""CLIP turns a photo or a text into 512 numbers. Things that belong together get similar numbers."""
import threading
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image

from library import to_length_one

MODEL_DIR = Path(__file__).parent / "models"         # filled on first use, not part of the repository
MODEL_NAME = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"         # MIT licence
MODEL_VERSION = "1a25a446712ba5ee05982a381eed697ef9b435cf"   # always the same files, even if the authors change them

loaded = {}
model_lock = threading.Lock()


def load_model():
    """Load CLIP once. The first time it is downloaded (about 600 MB)."""
    if "model" not in loaded:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError:
            raise HTTPException(503, "The CLIP library is not installed. Run: pip install -r requirements.txt")
        try:
            options = {"revision": MODEL_VERSION, "cache_dir": str(MODEL_DIR)}
            model = CLIPModel.from_pretrained(MODEL_NAME, use_safetensors=True, **options)
            loaded["processor"] = CLIPProcessor.from_pretrained(MODEL_NAME, **options)
            loaded["model"] = model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
        except Exception as error:
            print(f"Could not load {MODEL_NAME}: {error}")
            raise HTTPException(503, "Could not get the model. Check your internet connection.")
    return loaded["model"], loaded["processor"]


def embed(image: Image.Image | None = None, text: str = "") -> np.ndarray:
    """Turn a photo or a text into 512 numbers. CLIP learned to give a photo and its description similar numbers."""
    with model_lock:
        model, processor = load_model()
        import torch

        with torch.inference_mode():
            if image is not None:
                answer = model.get_image_features(**processor(images=image, return_tensors="pt").to(model.device))
            else:
                answer = model.get_text_features(**processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(model.device))
        answer = getattr(answer, "pooler_output", answer)        # Transformers 5 wraps the numbers in an object, version 4 does not
        return to_length_one(answer[0].float().cpu().numpy())
