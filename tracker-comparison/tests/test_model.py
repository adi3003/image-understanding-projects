"""Tests that run the real model and both real trackers. They are skipped unless RUN_MODEL_TESTS=1."""
from types import SimpleNamespace

import numpy as np
import pytest

import main
import scores
import trackers

pytestmark = pytest.mark.model


def test_both_trackers_keep_the_number_of_a_moving_object(monkeypatch):
    """The model is replaced, the trackers are the real ones. One box moves 4 pixels in every frame."""
    from ultralytics.engine.results import Boxes
    import torch

    place = {"x": 100.0}

    def predict(frame, **options):
        place["x"] += 4
        row = torch.tensor([[place["x"], 100.0, place["x"] + 60, 180.0, 0.9, 0.0]])
        return [SimpleNamespace(boxes=Boxes(row, frame.shape[:2]))]

    monkeypatch.setattr(trackers, "load_model", lambda: SimpleNamespace(predict=predict))
    follower = trackers.Follower("people")
    background = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    answers = [follower.next(background.copy()) for _ in range(30)]
    for name in trackers.NAMES:
        numbers = {track for answer in answers for track, _ in answer[name]}
        assert numbers == {1} and len(answers[-1][name]) == 1
        assert follower.seconds[name] > 0


def test_sample_video(tmp_path):
    samples = sorted((main.HERE / "samples").glob("*.webm"))
    assert samples, "kaggle/run_on_kaggle.py puts the samples here"
    truth = scores.read_truth(samples[0].with_suffix(".txt").read_text(encoding="utf-8"))
    result = main.compare(samples[0], "birds", truth, tmp_path / "result.webm")
    assert result["frames"] > 50 and (tmp_path / "result.webm").stat().st_size > 10_000
    for row in result["trackers"]:
        assert row["tracks"] > 0 and row["score"]["missed"] < row["score"]["labels"]
