"""Everything between the model and the finished picture: the mask, clean edges and the new background. No model is needed here."""
import re

import cv2
import numpy as np
from PIL import Image

# Average colour and spread of the photos these models learned from.
MEAN, SPREAD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def model_input(image: Image.Image, size: int) -> np.ndarray:
    """Turn a photo into the numbers the model expects: one square picture, colours first, shifted and scaled."""
    pixels = np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float64)
    return ((pixels / 255 - MEAN) / SPREAD).transpose(2, 0, 1)[None].astype(np.float32)


def to_mask(answer: np.ndarray, width: int, height: int, sigmoid: bool) -> np.ndarray:
    """Turn the model's answer into a mask in the size of the photo: 0 is background, 1 is object, between is a soft edge."""
    answer = np.squeeze(answer).astype(np.float32)
    if sigmoid:
        answer = 1 / (1 + np.exp(-answer))
    answer = np.clip(answer, 0, 1)
    if answer.max() >= 0.5:          # stretch to the full range, but not when the model found almost nothing
        answer = (answer - answer.min()) / (answer.max() - answer.min() + 1e-6)
    return np.clip(cv2.resize(answer, (width, height), interpolation=cv2.INTER_LINEAR), 0, 1)


def clean_edges(pixels: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    """Take the old background colour out of the soft edges, for example the green around hair in front of grass.

    An edge pixel is a mix: pixel = mask * object + (1 - mask) * background. The average colours of the object and of
    the background around each pixel are known, so the equation gives the object's own colour.
    """
    around = lambda values: cv2.blur(values, (2 * radius + 1, 2 * radius + 1))
    alpha = mask[..., None]
    near_object = around(pixels * alpha) / (around(mask)[..., None] + 1e-5)
    near_background = around(pixels * (1 - alpha)) / (around(1 - mask)[..., None] + 1e-5)
    colour = near_object + alpha * (pixels - alpha * near_object - (1 - alpha) * near_background)
    return np.clip(colour, 0, 255)


def read_background(text: str) -> str | tuple[int, int, int]:
    """'transparent', 'blur' or a colour such as '#ffffff'."""
    text = text.strip().lower()
    if text in ("transparent", "blur"):
        return text
    if re.fullmatch(r"#[0-9a-f]{6}", text):
        return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))
    raise ValueError("The background must be transparent, blur or a colour such as #ffffff.")


def put_on(photo: Image.Image, mask: np.ndarray, background: str | tuple) -> Image.Image:
    """Cut the object out and put it on the new background."""
    pixels = np.asarray(photo, dtype=np.float32)
    radius = max(2, max(photo.size) // 150)
    colour = clean_edges(pixels, mask, radius)
    if background == "transparent":
        return Image.fromarray(np.dstack([colour, mask * 255]).round().astype(np.uint8), "RGBA")
    if background == "blur":
        # Blur only the background. A normal blur would smear the object's colours into it, as a glow.
        size, alpha = (8 * radius + 1, 8 * radius + 1), 1 - mask
        weight = cv2.blur(alpha, size)[..., None]
        blurred = cv2.blur(pixels * alpha[..., None], size) / np.maximum(weight, 1e-3)
        behind = np.where(weight > 1e-3, blurred, pixels)
    else:
        behind = np.full_like(pixels, background)
    mixed = mask[..., None] * colour + (1 - mask[..., None]) * behind
    return Image.fromarray(np.clip(mixed, 0, 255).round().astype(np.uint8), "RGB")
