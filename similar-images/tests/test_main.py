"""Tests for the web part, with a stand-in for CLIP."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
import uploads
from library import Library, to_length_one

client = TestClient(main.app)
COLOURS = {"red": (220, 30, 30), "green": (30, 200, 30), "blue": (30, 30, 220)}


def photo(colour="red", width=640, height=480, kind="JPEG", **options) -> bytes:
    file = io.BytesIO()
    Image.new("RGB", (width, height), COLOURS.get(colour, colour)).save(file, kind, **options)
    return file.getvalue()


def add(data: bytes, name="photo.jpg"):
    return client.post("/api/photos", files={"file": (name, data)})


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    """The stand-in describes a photo by its middle colour, and a text by the colour it names."""
    calls = []

    def embed(image=None, text=""):
        calls.append(text or image.size)
        colour = COLOURS[text] if image is None else image.getpixel((image.width // 2, image.height // 2))
        return to_length_one(np.array(colour, dtype=np.float32))

    monkeypatch.setattr(main, "embed", embed)
    monkeypatch.setattr(main, "library", Library())
    return calls


def test_search_with_words_and_with_a_photo():
    for name in COLOURS:
        assert add(photo(name), f"{name}.jpg").json()["new"]
    by_text = client.post("/api/search", data={"text": "green", "count": 2}).json()["photos"]
    assert by_text[0]["name"] == "green.jpg" and by_text[0]["score"] == pytest.approx(1, abs=0.01) and len(by_text) == 2
    by_photo = client.post("/api/search", files={"file": ("x.png", photo((20, 20, 180), kind="PNG"))}).json()["photos"]
    assert by_photo[0]["name"] == "blue.jpg"
    assert client.get("/api/photos").json()["count"] == 3        # the searched photo was not added


def test_the_same_file_is_added_once(fake_model):
    assert add(photo()).json() == {"new": True, "count": 1}
    assert add(photo(), "copy.jpg").json() == {"new": False, "count": 1}
    assert len(fake_model) == 1


def test_doubles():
    add(photo("red"), "a.jpg")
    add(photo("blue"), "b.jpg")
    add(photo("red", 320, 240), "a-small.jpg")
    groups = client.get("/api/doubles").json()["groups"]
    assert [[item["name"] for item in group] for group in groups] == [["a.jpg", "a-small.jpg"]]
    assert client.get("/api/doubles?limit=0.2").status_code == 422


def test_small_copy_and_removing():
    add(photo("red", 2000, 1000))
    photo_id = client.get("/api/photos").json()["photos"][0]["id"]
    picture = client.get(f"/api/photos/{photo_id}/picture")
    assert picture.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(picture.content)).size == (480, 240)
    add(photo("blue"), "b.jpg")
    assert client.delete(f"/api/photos/{photo_id}").json() == {"count": 1}
    assert client.get(f"/api/photos/{photo_id}/picture").status_code == 404
    assert [item["name"] for item in client.post("/api/search", data={"text": "red"}).json()["photos"]] == ["b.jpg"]
    assert client.delete("/api/photos").json() == {"count": 0}
    assert add(photo()).json() == {"new": True, "count": 1}      # works again after emptying


def test_newest_first():
    for name in COLOURS:
        add(photo(name), name)
    assert [item["name"] for item in client.get("/api/photos?count=2").json()["photos"]] == ["blue", "green"]


def test_rotated_phone_photo(fake_model):
    exif = Image.Exif()
    exif[0x0112] = 6                 # "turn me by 90 degrees"
    add(photo(exif=exif))
    assert fake_model == [(480, 640)]


def test_search_needs_photos_and_a_question():
    assert client.post("/api/search", data={"text": "red"}).status_code == 400
    add(photo())
    assert client.post("/api/search", data={"text": "  "}).status_code == 400


@pytest.mark.parametrize("data, code", [
    (b"", 400), (b"this is not a photo", 400), (b"x" * (uploads.MAX_BYTES + 1), 413), (photo("red", 8000, 6000, "PNG"), 413),
], ids=["empty", "no photo", "too many bytes", "too many pixels"])
def test_bad_files(fake_model, data, code):
    reply = add(data)
    assert reply.status_code == code and isinstance(reply.json()["detail"], str)
    assert fake_model == [] and client.get("/api/photos").json()["count"] == 0


def test_page_and_health():
    assert "Similar images" in client.get("/").text
    assert client.get("/api/health").json() == {"status": "ok"}
