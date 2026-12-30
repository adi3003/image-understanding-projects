"""Cut a big photo into tiles, and join the boxes that were found in the tiles. No model is needed here."""
import cv2
import numpy as np

OVERLAP = 0.2                        # neighbour tiles share this part, so an object on a border is whole in one of them
SAME_OBJECT = 0.5                    # two boxes are the same vehicle when they share this part of the smaller box


def starts(length: int, tile: int) -> list[int]:
    """Where the tiles begin along one side. The last tile ends exactly at the edge of the photo."""
    if length <= tile:
        return [0]
    step = round(tile * (1 - OVERLAP))
    return [*range(0, length - tile, step), length - tile]


def make_tiles(width: int, height: int, tile: int) -> list[tuple[int, int, int, int]]:
    """Cover the photo with overlapping tiles: (left, top, right, bottom)."""
    return [(x, y, min(x + tile, width), min(y + tile, height)) for y in starts(height, tile) for x in starts(width, tile)]


def is_cut(corners: list, tile: tuple, width: int, height: int, margin: float = 2) -> bool:
    """Does the box touch a tile border that is inside the photo? Then the tile may show only a part of the vehicle."""
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    left, top, right, bottom = tile
    return (
        (left > 0 and min(xs) <= left + margin) or (top > 0 and min(ys) <= top + margin)
        or (right < width and max(xs) >= right - margin) or (bottom < height and max(ys) >= bottom - margin)
    )


def shared_part(a: list, b: list) -> float:
    """The shared area of two turned boxes, as a part of the smaller one.

    The usual IoU divides by both areas together. It is small when a half vehicle lies on the whole one, so it would
    count that vehicle twice. This value is 1 in that case.
    """
    a, b = np.float32(a), np.float32(b)
    smaller = min(cv2.contourArea(a), cv2.contourArea(b))
    return cv2.intersectConvexConvex(a, b)[0] / smaller if smaller > 0 else 0.0


def join(found: list[dict]) -> list[dict]:
    """Keep one box per vehicle. Whole boxes win over cut ones, then the higher score wins."""
    kept, bounds = [], np.empty((0, 4))
    for item in sorted(found, key=lambda item: (item["cut"], -item["score"])):
        points = np.array(item["corners"])
        low, high = points.min(axis=0), points.max(axis=0)
        # Only boxes that are close enough to touch need the exact test.
        close = np.flatnonzero((bounds[:, 0] < high[0]) & (bounds[:, 2] > low[0]) & (bounds[:, 1] < high[1]) & (bounds[:, 3] > low[1]))
        if any(shared_part(item["corners"], kept[i]["corners"]) >= SAME_OBJECT for i in close):
            continue
        kept.append(item)
        bounds = np.vstack([bounds, [*low, *high]])
    return kept


def model_view(found: list[dict], shrink: float) -> float | None:
    """The middle length of the vehicles in pixels, as the model sees them after the photo or tile was resized."""
    lengths = [max(np.hypot(*np.subtract(item["corners"][0], item["corners"][1])), np.hypot(*np.subtract(item["corners"][1], item["corners"][2]))) for item in found]
    return round(float(np.median(lengths)) * shrink, 1) if lengths else None
