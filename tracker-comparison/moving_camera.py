"""Turn a video from a fixed camera into one from a moving camera, together with its labels.

Only a window of the picture is shown, and the window moves as if somebody held the camera. The movement is known
exactly, so the labels stay exactly right. This makes a fair test: the same animals, only the camera is different.
"""
import math


def window_place(seconds: float, room_x: int, room_y: int) -> tuple[int, int]:
    """Left and top corner of the window: a slow swing over the room that there is, plus a quick small shake."""
    swing_x, shake_x = math.sin(2 * math.pi * seconds / 3.1), math.sin(2 * math.pi * seconds / 0.41)
    swing_y, shake_y = math.sin(2 * math.pi * seconds / 4.3), math.sin(2 * math.pi * seconds / 0.37)
    return round(room_x / 2 * (1 + 0.85 * swing_x + 0.15 * shake_x)), round(room_y / 2 * (1 + 0.85 * swing_y + 0.15 * shake_y))


def move_boxes(objects: list, place: tuple[int, int], width: int, height: int) -> list:
    """The labels as seen in the window. Objects that are more than half outside are left out."""
    x, y = place
    seen = []
    for thing, (left, top, right, bottom) in objects:
        box = [max(0, left - x), max(0, top - y), min(width, right - x), min(height, bottom - y)]
        visible = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
        if visible >= 0.5 * (right - left) * (bottom - top):
            seen.append((thing, box))
    return seen
