"""Tests for the mask, the edges and the new background. The expected values are worked out by hand."""
import numpy as np
import pytest
from PIL import Image

import cutout

RED, GREEN = (200, 30, 30), (20, 160, 40)


def two_halves(width=120, height=80):
    """A red object on the left, a green background on the right, and the mask that says so."""
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[:, :width // 2], pixels[:, width // 2:] = RED, GREEN
    mask = np.zeros((height, width), dtype=np.float32)
    mask[:, :width // 2] = 1
    return Image.fromarray(pixels), mask


def test_model_input_has_the_right_shape_and_scale():
    white = cutout.model_input(Image.new("RGB", (50, 30), "white"), 320)
    assert white.shape == (1, 3, 320, 320) and white.dtype == np.float32
    assert white[0, :, 0, 0] == pytest.approx((1 - cutout.MEAN) / cutout.SPREAD, abs=1e-5)


def test_mask_gets_the_size_of_the_photo_and_the_full_range():
    answer = np.full((1, 1, 32, 32), 0.1, dtype=np.float32)
    answer[..., 8:24, 8:24] = 0.9
    mask = cutout.to_mask(answer, 200, 100, sigmoid=False)
    assert mask.shape == (100, 200)
    assert mask[0, 0] == pytest.approx(0, abs=0.01) and mask[50, 100] == pytest.approx(1, abs=0.01)


def test_mask_from_raw_scores():
    answer = np.full((1, 1, 32, 32), -8.0, dtype=np.float32)
    answer[..., 8:24, 8:24] = 8
    mask = cutout.to_mask(answer, 32, 32, sigmoid=True)
    assert mask[16, 16] > 0.99 and mask[0, 0] < 0.01


def test_weak_answers_are_not_made_stronger():
    answer = np.random.default_rng(0).uniform(0, 0.2, (1, 1, 32, 32)).astype(np.float32)
    assert cutout.to_mask(answer, 32, 32, sigmoid=False).max() <= 0.2


def test_old_background_colour_leaves_the_edges():
    # Object and background are mixed half and half in the middle column, as in a real photo with a soft edge.
    image, mask = two_halves()
    pixels = np.asarray(image, dtype=np.float32).copy()
    pixels[:, 59:61] = (np.array(RED) + np.array(GREEN)) / 2
    mask[:, 59:61] = 0.5
    edge = cutout.clean_edges(pixels, mask, radius=4)[40, 59]
    # It was 50% object colour. Now it is 89%, worked out by hand from the formula.
    assert edge == pytest.approx(0.894 * np.array(RED) + 0.106 * np.array(GREEN), abs=1)
    assert cutout.clean_edges(pixels, mask, radius=4)[40, 10] == pytest.approx(RED, abs=0.01)      # inside, nothing changes


def test_transparent_background():
    result = cutout.put_on(*two_halves(), "transparent")
    assert result.mode == "RGBA"
    assert result.getpixel((10, 40)) == (*RED, 255)
    assert result.getpixel((110, 40))[3] == 0


def test_colour_background():
    result = cutout.put_on(*two_halves(), (0, 0, 255))
    assert result.getpixel((10, 40)) == RED and result.getpixel((110, 40)) == (0, 0, 255)


def test_blurred_background_takes_no_colour_from_the_object():
    result = cutout.put_on(*two_halves(), "blur")
    assert result.getpixel((10, 40)) == RED
    assert result.getpixel((62, 40)) == pytest.approx(GREEN, abs=1)


def test_read_background():
    assert cutout.read_background(" Blur ") == "blur"
    assert cutout.read_background("#0A10fF") == (10, 16, 255)
    for text in ("", "white", "#fff", "#12345g"):
        with pytest.raises(ValueError):
            cutout.read_background(text)
