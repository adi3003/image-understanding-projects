"""Tests for the web part, with a stand-in for the model."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
import uploads

client = TestClient(main.app)


def photo(width=640, height=480, kind="JPEG", **options) -> bytes:
    file = io.BytesIO()
    Image.new("RGB", (width, height), "#888").save(file, kind, **options)
    return file.getvalue()


def send(data: bytes, **form):
    return client.post("/api/remove", files={"file": ("photo.jpg", data)}, data=form)


def as_picture(reply) -> Image.Image:
    return Image.open(io.BytesIO(reply.content))


@pytest.fixture
def fake_model(monkeypatch):
    calls = []

    def find(image, name):
        calls.append((image.size, name))
        mask = np.zeros((image.height, image.width), dtype=np.float32)
        mask[:, :image.width // 4] = 1
        return mask

    monkeypatch.setattr(main, "find_object", find)
    monkeypatch.setattr(main, "last", {})
    return calls


def test_api_answer(fake_model):
    reply = send(photo())
    assert reply.headers["content-type"] == "image/png" and reply.headers["x-kept"] == "0.250"
    picture = as_picture(reply)
    assert picture.size == (640, 480) and picture.getpixel((5, 5))[3] == 255 and picture.getpixel((600, 5))[3] == 0
    assert fake_model == [((640, 480), "quick")]


def test_a_new_background_does_not_need_the_model_again(fake_model):
    data = photo()
    send(data)
    assert as_picture(send(data, background="#ff0000")).getpixel((600, 5)) == (255, 0, 0)
    assert len(fake_model) == 1
    send(data, model="best")
    send(photo(300, 200), model="best")
    assert len(fake_model) == 3


def test_large_photo_is_made_smaller(fake_model):
    assert as_picture(send(photo(5000, 2000))).size == (2500, 1000)


def test_rotated_phone_photo(fake_model):
    exif = Image.Exif()
    exif[0x0112] = 6                 # "turn me by 90 degrees"
    assert as_picture(send(photo(exif=exif))).size == (480, 640)


def test_photo_without_an_object(fake_model, monkeypatch):
    monkeypatch.setattr(main, "find_object", lambda image, name: np.zeros((image.height, image.width), dtype=np.float32))
    reply = send(photo())
    assert reply.status_code == 422 and "no clear object" in reply.json()["detail"]


@pytest.mark.parametrize("data, code", [
    (b"", 400), (b"this is not a photo", 400), (b"x" * (uploads.MAX_BYTES + 1), 413), (photo(8000, 6000, "PNG"), 413),
], ids=["empty", "no photo", "too many bytes", "too many pixels"])
def test_bad_files(fake_model, data, code):
    reply = send(data)
    assert reply.status_code == code and isinstance(reply.json()["detail"], str)
    assert fake_model == []


def test_wrong_settings(fake_model):
    assert send(photo(), model="huge").status_code == 400
    assert send(photo(), background="pink").status_code == 400


def test_page_and_health():
    assert "Background removal" in client.get("/").text
    assert client.get("/api/health").json() == {"status": "ok"}
    assert set(client.get("/api/info").json()) == {"samples", "downloaded"}
