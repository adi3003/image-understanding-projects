"""Tests for the web part, with a stand-in for the model and the trackers."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
import trackers
import uploads

client = TestClient(main.app)


class FakeFollower:
    """One object that does not move. ByteTrack keeps its number, BoT-SORT changes it after 5 frames."""

    def __init__(self, kind):
        self.kind, self.count, self.seconds = kind, 0, {"bytetrack": 0.02, "botsort": 0.2}

    def next(self, frame):
        self.count += 1
        place = [10, 10, 40, 40]
        return {"bytetrack": [(1, place)], "botsort": [(1 if self.count <= 5 else 2, place)]}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(trackers, "Follower", FakeFollower)


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("clip") / "clip.webm"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), 50, (64, 48))
    for number in range(20):
        writer.write(np.full((48, 64, 3), 40 + number, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def send(data: bytes, truth: str | None = None, **form):
    files = {"file": ("clip.webm", data)}
    if truth is not None:
        files["truth"] = ("labels.txt", truth.encode())
    return client.post("/api/compare", files=files, data=form)


def test_without_labels(fake, clip):
    reply = send(clip, kind="birds").json()
    # 20 frames at 50 per second: every second frame is used, that is 10 frames or 0.4 seconds.
    assert (reply["frames"], reply["video_seconds"]) == (10, 0.4)
    first, second = reply["trackers"]
    assert first == {"name": "ByteTrack", "tracks": 1, "middle_seconds": 0.4, "shorter_than_a_second": 1, "milliseconds_per_frame": 2.0, "score": None}
    assert (second["name"], second["tracks"], second["milliseconds_per_frame"]) == ("BoT-SORT", 2, 20.0)
    assert client.get(reply["video_url"]).content[:4] == b"\x1aE\xdf\xa3"
    assert client.get("/api/progress").json()["done"] == 10


def test_with_labels(fake, clip):
    truth = "\n".join(f"{frame},1,10,10,30,30,1,-1,-1,-1" for frame in range(1, 21))
    first, second = (item["score"] for item in send(clip, truth).json()["trackers"])
    assert (first["labels"], first["switches"], first["idf1"]) == (10, 0, 1)         # labels of skipped frames do not count
    assert (second["labels"], second["switches"], second["idf1"]) == (10, 1, 0.5)


def test_wrong_labels(fake, clip):
    reply = send(clip, "this is not a label file")
    assert reply.status_code == 400 and "Line 1" in reply.json()["detail"]


@pytest.mark.parametrize("data, code", [
    (b"", 400), (b"this is not a video", 400), (b"\x1aE\xdf\xa3 broken", 400), (b"x" * (uploads.MAX_BYTES + 1), 413),
], ids=["empty", "no video", "broken video", "too many bytes"])
def test_bad_files(fake, data, code):
    reply = send(data)
    assert reply.status_code == code and isinstance(reply.json()["detail"], str)


def test_the_app_is_free_again_after_a_bad_file(fake, clip):
    send(b"\x1aE\xdf\xa3 broken")
    assert send(clip).status_code == 200


def test_only_one_video_at_a_time(fake, clip):
    with main.busy:
        assert send(clip).status_code == 409


def test_unknown_kind(fake, clip):
    assert send(clip, kind="ghosts").status_code == 400


def test_page_and_health():
    assert "ByteTrack or BoT-SORT" in client.get("/").text
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/info").json()["kinds"][0] == "people"
