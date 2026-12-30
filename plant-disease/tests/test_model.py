"""Tests that run the trained weights. They are skipped unless RUN_MODEL_TESTS=1."""
import pytest
from PIL import Image

import main
import model
from leaves import CLASSES

pytestmark = pytest.mark.model


def test_scores_have_the_right_classes_and_add_up_to_one():
    scores = model.score_leaf(Image.new("RGB", (300, 200), "#4a8a3a"))
    assert set(scores) == set(CLASSES)
    assert sum(scores.values()) == pytest.approx(1, abs=0.01)


def test_samples_give_answers():
    samples = sorted((main.HERE / "samples").glob("*.jpg"))
    assert samples, "train.py puts the samples here"
    answers = [main.make_answer(model.score_leaf(Image.open(path).convert("RGB")), 0.5) for path in samples]
    assert sum(answer["sure"] for answer in answers) >= len(answers) / 2
