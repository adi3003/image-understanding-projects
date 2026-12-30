"""Tests that run the real model. They are skipped unless RUN_MODEL_TESTS=1."""
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import main
import model

pytestmark = pytest.mark.model


def test_a_sample_has_vehicles_and_gives_the_same_answer_every_time():
    samples = sorted((Path(main.HERE) / "samples").glob("*.jpg"))
    assert samples, "kaggle/run_on_kaggle.py puts the samples here"
    photo = Image.open(samples[0]).convert("RGB")
    first, second = (main.search(photo, 1024, 0.25)["vehicles"] for _ in range(2))
    assert first and first == second


def test_an_empty_field_has_no_vehicles():
    field = Image.new("RGB", (1024, 1024), "#5a7a45")
    ImageDraw.Draw(field).line((0, 450, 1024, 450), fill="#777777", width=60)
    assert model.find_vehicles(field, 0.25) == []
