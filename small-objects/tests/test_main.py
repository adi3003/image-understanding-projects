"""Tests for the web part, with a stand-in for the model."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
import uploads

client = TestClient(main.app)


def box(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def photo(width=640, height=480, kind="JPEG", **options) -> bytes:
    file = io.BytesIO()
    Image.new("RGB", (width, height), "#888").save(file, kind, **options)
    return file.getvalue()


def send(data: bytes, **form):
    return client.post("/api/search", files={"file": ("photo.jpg", data)}, data=form)


@pytest.fixture
def fake_model(monkeypatch):
    calls = []

    def find(picture, confidence):
        calls.append((picture.size, confidence))
        return [{"label": "small", "score": 0.8, "corners": box(10, 10, 60, 30)}]

    monkeypatch.setattr(main, "find_vehicles", find)
    return calls


def test_tile_positions_are_moved_back_to_the_photo(fake_model):
    reply = send(photo(1100, 600), tile=1024, confidence=0.4).json()
    # Two tiles, starting at x = 0 and x = 76. The stand-in finds a vehicle at the same place in each.
    assert fake_model == [((1024, 600), 0.4), ((1024, 600), 0.4)]
    assert [item["corners"][0] for item in reply["vehicles"]] == [[10, 10], [86, 10]]
    assert (reply["width"], reply["height"], reply["tiles"], reply["doubles_removed"]) == (1100, 600, 2, 0)
    assert reply["counts"] == {"small": 2, "large": 0}


def test_without_tiles_the_photo_is_searched_once(fake_model):
    reply = send(photo(2048, 1000), tile=0).json()
    assert fake_model == [((2048, 1000), 0.25)]
    assert reply["length_for_model"] == 25               # 50 pixels, and the photo is shrunk to half


def test_photo_without_vehicles(monkeypatch):
    monkeypatch.setattr(main, "find_vehicles", lambda picture, confidence: [])
    reply = send(photo()).json()
    assert reply["vehicles"] == [] and reply["length_for_model"] is None


def test_rotated_phone_photo(fake_model):
    exif = Image.Exif()
    exif[0x0112] = 6                 # "turn me by 90 degrees"
    assert send(photo(exif=exif)).json()["width"] == 480


@pytest.mark.parametrize("data, code", [
    (b"", 400), (b"this is not a photo", 400), (b"x" * (uploads.MAX_BYTES + 1), 413), (photo(8000, 6000, "PNG"), 413),
], ids=["empty", "no photo", "too many bytes", "too many pixels"])
def test_bad_files(fake_model, data, code):
    reply = send(data)
    assert reply.status_code == code and isinstance(reply.json()["detail"], str)
    assert fake_model == []


def test_wrong_settings(fake_model):
    assert send(photo(), tile=1).status_code == 400
    assert send(photo(), confidence=2).status_code == 422


def test_page_and_health():
    assert "Small objects in big photos" in client.get("/").text
    assert client.get("/api/health").json() == {"status": "ok"}
