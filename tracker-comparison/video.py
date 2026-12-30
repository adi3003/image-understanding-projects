"""Read a video frame by frame, and draw the tracks of both trackers next to each other."""
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException

MAX_SECONDS = 20
TARGET_FPS = 25                      # more frames only cost time
HALF_WIDTH = 640                     # the result shows two pictures of at most this width
TRAIL = 25                           # how many old places are drawn as a line behind each object
COLOURS = [(60, 76, 231), (219, 152, 52), (113, 204, 46), (15, 196, 241), (182, 89, 155), (156, 188, 26), (34, 126, 230), (255, 255, 255), (180, 105, 255), (128, 128, 0)]


def looks_like_video(data: bytes) -> bool:
    """Check the first bytes, because a file name can say anything."""
    is_mp4 = data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")   # MP4 and MOV
    is_webm = data[:4] == b"\x1aE\xdf\xa3"
    is_avi = data[:4] == b"RIFF" and data[8:12] == b"AVI "
    return is_mp4 or is_webm or is_avi


def video_info(path: Path, longest: float = MAX_SECONDS) -> dict:
    """Read size and frame rate, and decide how many frames to skip."""
    video = cv2.VideoCapture(str(path))
    opened, first = video.read()
    fps, frames = video.get(cv2.CAP_PROP_FPS), int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video.release()
    if not opened:
        raise HTTPException(400, "This is not a video I can read. Use MP4, WebM, MOV or AVI.")
    if not 1 <= fps <= 240:
        fps = 30.0                   # some files do not store their speed
    if frames / fps > longest + 0.5:
        raise HTTPException(400, f"The video is longer than {longest:g} seconds. Please cut it first.")
    step = max(1, round(fps / TARGET_FPS))
    return {"fps": fps / step, "step": step, "frames": max(frames, 0) // step, "width": first.shape[1], "height": first.shape[0]}


def read_frames(path: Path, step: int, limit: int):
    """Yield (frame number, picture). The numbers count from 1 and include the skipped frames, as in the label files."""
    video = cv2.VideoCapture(str(path))
    try:
        for index in range(limit * step):
            if not video.grab():
                break
            if index % step == 0:
                good, frame = video.retrieve()
                if not good:
                    break
                yield index + 1, frame
    finally:
        video.release()


def half_size(width: int, height: int) -> tuple[int, int]:
    """The size of one of the two pictures. Video formats want even numbers."""
    scale = min(1, HALF_WIDTH / width)
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


class Painter:
    """Draws the boxes, the track numbers and a line behind each object, for one tracker."""

    def __init__(self, title: str, width: int, height: int):
        self.title, self.size = title, half_size(width, height)
        self.scale = self.size[0] / width
        self.trails = defaultdict(lambda: deque(maxlen=TRAIL))
        self.seen = set()

    def draw(self, frame: np.ndarray, tracks: list) -> np.ndarray:
        picture = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        for number, box in tracks:
            self.seen.add(number)
            colour = COLOURS[number % len(COLOURS)]
            left, top, right, bottom = (round(value * self.scale) for value in box)
            trail = self.trails[number]
            trail.append(((left + right) // 2, (top + bottom) // 2))
            cv2.polylines(picture, [np.array(trail, dtype=np.int32)], False, colour, 2)
            cv2.rectangle(picture, (left, top), (right, bottom), colour, 2)
            place = (max(0, left), max(18, top - 5))
            cv2.putText(picture, str(number), place, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(picture, str(number), place, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        cv2.rectangle(picture, (0, 0), (min(self.size[0], 250), 28), (0, 0, 0), -1)
        cv2.putText(picture, f"{self.title}: {len(self.seen)} tracks", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return picture


class SideBySide:
    """Writes the result video. VP8 in a WebM file plays in every modern browser and needs no extra program."""

    def __init__(self, target: Path, titles: list[str], width: int, height: int, fps: float):
        self.painters = [Painter(title, width, height) for title in titles]
        wide, high = self.painters[0].size
        self.writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"VP80"), fps, (wide * len(titles), high))

    def add(self, frame: np.ndarray, answers: list[list]):
        self.writer.write(np.hstack([painter.draw(frame, tracks) for painter, tracks in zip(self.painters, answers)]))

    def close(self):
        self.writer.release()
