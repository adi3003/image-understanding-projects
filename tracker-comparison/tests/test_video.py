"""Tests for reading and drawing, with small made videos."""
import cv2
import numpy as np
import pytest
from fastapi import HTTPException

import video


def make_video(path, frames=30, fps=50, size=(64, 48)):
    """Every frame is brighter than the one before."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    for number in range(frames):
        writer.write(np.full((size[1], size[0], 3), min(255, 20 + number * 6), dtype=np.uint8))
    writer.release()
    return path


def test_info_and_skipped_frames(tmp_path):
    path = make_video(tmp_path / "clip.webm")
    info = video.video_info(path)
    assert (info["fps"], info["step"], info["width"], info["height"]) == (25, 2, 64, 48)
    frames = list(video.read_frames(path, step=2, limit=100))
    assert [number for number, _ in frames] == list(range(1, 31, 2))
    assert frames[10][1].mean() == pytest.approx(20 + 20 * 6, abs=5)         # really the 21st frame of the file
    assert len(list(video.read_frames(path, step=2, limit=5))) == 5


def test_too_long_and_broken_videos(tmp_path):
    with pytest.raises(HTTPException, match="longer"):
        video.video_info(make_video(tmp_path / "long.webm", frames=110, fps=5))
    broken = tmp_path / "broken.webm"
    broken.write_bytes(b"\x1aE\xdf\xa3 this is not a video")
    with pytest.raises(HTTPException, match="not a video"):
        video.video_info(broken)


def test_first_bytes():
    assert video.looks_like_video(b"\0\0\0\x18ftypmp42") and video.looks_like_video(b"\x1aE\xdf\xa3....")
    assert not video.looks_like_video(b"\xff\xd8\xff\xe0 a photo") and not video.looks_like_video(b"")


def test_size_of_the_result():
    assert video.half_size(1920, 1080) == (640, 360)
    assert video.half_size(320, 240) == (320, 240)
    assert all(value % 2 == 0 for value in video.half_size(721, 1283))


def test_drawing_counts_the_tracks_and_leaves_the_frame_alone():
    painter = video.Painter("ByteTrack", 1280, 720)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    picture = painter.draw(frame, [(1, [200, 200, 400, 400]), (2, [600, 200, 700, 300])])
    assert picture.shape == (360, 640, 3) and frame.max() == 0
    assert picture[150, 100].tolist() == list(video.COLOURS[1])              # the left side of box 1, at half the size
    painter.draw(frame, [(1, [210, 200, 410, 400])])
    assert painter.seen == {1, 2} and list(painter.trails[1]) == [(150, 150), (155, 150)]
