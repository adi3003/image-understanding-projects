"""Tests that run the real model. They are skipped unless RUN_MODEL_TESTS=1."""
import numpy as np
import pytest
from PIL import Image

from model import embed

pytestmark = pytest.mark.model
COLOURS = {"red": (220, 30, 30), "green": (30, 200, 30), "blue": (30, 30, 220)}


def test_words_find_the_right_colour():
    pictures = {name: embed(Image.new("RGB", (300, 300), colour)) for name, colour in COLOURS.items()}
    for name in COLOURS:
        text = embed(text=f"a plain {name} picture")
        assert text.shape == (512,) and np.linalg.norm(text) == pytest.approx(1, abs=1e-4)
        assert max(pictures, key=lambda other: float(pictures[other] @ text)) == name
