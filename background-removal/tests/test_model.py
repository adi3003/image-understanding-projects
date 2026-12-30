"""Tests for the model files. The last test runs the real models, so it is skipped unless RUN_MODEL_TESTS=1."""
import io

import pytest
from fastapi import HTTPException
from PIL import Image, ImageDraw

import model


def download_from(monkeypatch, tmp_path, answer):
    monkeypatch.setattr(model, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(model.urllib.request, "urlopen", answer)
    with pytest.raises(HTTPException) as error:
        model.get_model_file("quick")
    assert error.value.status_code == 503 and not list(tmp_path.glob("*.onnx"))
    return error.value.detail


def test_no_internet_gives_a_clear_message(monkeypatch, tmp_path):
    def no_internet(*args, **kwargs):
        raise OSError("no network")

    assert "internet" in download_from(monkeypatch, tmp_path, no_internet)


def test_half_downloaded_model_is_not_used(monkeypatch, tmp_path):
    assert "not complete" in download_from(monkeypatch, tmp_path, lambda *args, **kwargs: io.BytesIO(b"half a model"))


@pytest.mark.model
@pytest.mark.parametrize("name", list(model.MODELS))
def test_real_models_cut_out_a_red_ball(name):
    image = Image.new("RGB", (400, 300), "#dfe6ee")
    ImageDraw.Draw(image).ellipse((130, 80, 270, 220), fill="#c22020")
    mask = model.find_object(image, name)
    assert mask[150, 200] > 0.9 and mask[20, 20] < 0.1
