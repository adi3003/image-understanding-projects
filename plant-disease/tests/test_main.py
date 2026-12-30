"""Tests for the web part, with a stand-in for the model."""
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
import model
import uploads
from leaves import CLASSES

client = TestClient(main.app)


def photo(width=640, height=480, kind="JPEG", **options) -> bytes:
    file = io.BytesIO()
    Image.new("RGB", (width, height), "#4a8a3a").save(file, kind, **options)
    return file.getvalue()


def send(data: bytes):
    return client.post("/api/check", files={"file": ("leaf.jpg", data)})


@pytest.fixture
def fake_model(monkeypatch):
    calls = []

    def score_leaf(image):
        calls.append(image.size)
        return {name: 0.6 if name == "Potato___Late_blight" else 0.4 / 37 for name in CLASSES}

    monkeypatch.setattr(model, "score_leaf", score_leaf)
    monkeypatch.setattr(model, "training_results", lambda: {"limit": 0.5})
    return calls


def test_api_answer(fake_model):
    reply = send(photo()).json()
    assert reply["sure"] and reply["guesses"][0] == {"plant": "Potato", "condition": "Late blight", "cause": "water mould", "healthy": False, "score": 0.6}
    assert len(reply["guesses"]) == 3 and fake_model == [(640, 480)]


def test_api_uses_the_score_limit_from_the_training(fake_model, monkeypatch):
    monkeypatch.setattr(model, "training_results", lambda: {"limit": 0.7})
    assert send(photo()).json()["sure"] is False


def test_rotated_phone_photo(fake_model):
    exif = Image.Exif()
    exif[0x0112] = 6                 # "turn me by 90 degrees"
    send(photo(exif=exif))
    assert fake_model == [(480, 640)]


@pytest.mark.parametrize("data, code", [
    (b"", 400), (b"this is not a photo", 400), (b"x" * (uploads.MAX_BYTES + 1), 413), (photo(8000, 6000, "PNG"), 413),
], ids=["empty", "no photo", "too many bytes", "too many pixels"])
def test_bad_files(fake_model, data, code):
    reply = send(data)
    assert reply.status_code == code and isinstance(reply.json()["detail"], str)
    assert fake_model == []


def test_missing_weights_give_a_clear_message(monkeypatch, tmp_path):
    monkeypatch.setattr(model, "WEIGHTS", tmp_path / "best.pt")
    monkeypatch.setattr(model, "loaded", {})
    reply = send(photo())
    assert reply.status_code == 503 and "train.py" in reply.json()["detail"]
    assert client.get("/api/info").json()["ready"] is False


def test_info_shows_the_test_numbers(monkeypatch, tmp_path):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"limit": 0.61, "test": {"lab": {"photos": 100}}}), encoding="utf-8")
    monkeypatch.setattr(model, "RESULTS", results)
    info = client.get("/api/info").json()
    assert info["limit"] == 0.61 and info["test"]["lab"]["photos"] == 100 and len(info["plants"]) == 14


def test_page_and_health():
    assert "Plant disease check" in client.get("/").text
    assert client.get("/api/health").json() == {"status": "ok"}
