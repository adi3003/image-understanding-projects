"""Compare tracks with the truth: how often was something missed, invented or given a new number? No model is needed here.

Tracks and truth have the same form: {frame number: [(object number, [left, top, right, bottom]), ...]}.
"""
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

SAME_PLACE = 0.5                     # a track is on an object when their boxes overlap with IoU 0.5 or more


def read_truth(text: str) -> dict[int, list]:
    """Read labels in the format of the MOT Challenge: frame, object, left, top, width, height, and more that is not used."""
    truth = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            frame, thing, left, top, width, height = (float(value) for value in line.split(",")[:6])
            truth.setdefault(int(frame), []).append((int(thing), [left, top, left + width, top + height]))
        except (ValueError, OverflowError):
            raise ValueError(f"Line {number} of the labels is wrong. Each line needs: frame,object,left,top,width,height")
    return truth


def write_truth(truth: dict[int, list]) -> str:
    """The opposite of read_truth."""
    lines = []
    for frame in sorted(truth):
        for thing, (left, top, right, bottom) in truth[frame]:
            lines.append(f"{frame},{thing},{left:.1f},{top:.1f},{right - left:.1f},{bottom - top:.1f},1,-1,-1,-1")
    return "\n".join(lines)


def overlaps(a: list, b: list) -> np.ndarray:
    """IoU of every box in a with every box in b: shared area divided by the area of both together."""
    if not a or not b:
        return np.zeros((len(a), len(b)))
    a, b = np.array(a, dtype=float)[:, None], np.array(b, dtype=float)[None]
    wide = np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])
    high = np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])
    shared = np.clip(wide, 0, None) * np.clip(high, 0, None)
    area = lambda box: (box[..., 2] - box[..., 0]) * (box[..., 3] - box[..., 1])
    return shared / (area(a) + area(b) - shared)


def pair_up(value: np.ndarray, keep: dict[int, int]) -> dict[int, int]:
    """Give every object at most one track. Pairs from before stay together as long as they still overlap.

    Without that rule, two objects that come close could swap their tracks for one frame only because of a small shake.
    """
    pairs = {}
    for i, j in sorted(keep.items(), key=lambda pair: -value[pair]):
        if value[i, j] >= SAME_PLACE and j not in pairs.values():
            pairs[i] = j
    open_value = np.where(value >= SAME_PLACE, 1 + value, 0)     # the 1 makes more pairs better than closer pairs
    open_value[list(pairs)] = 0
    open_value[:, list(pairs.values())] = 0
    for i, j in zip(*linear_sum_assignment(-open_value)):
        if open_value[i, j] > 0:
            pairs[int(i)] = int(j)
    return pairs


def score(truth: dict[int, list], tracks: dict[int, list], frames: list[int]) -> dict:
    """Compare tracks with the truth in the given frames.

    switches  an object is followed by another track than before
    mota      1 - (missed + false + switches) / objects. It mostly shows how good the detector is.
    idf1      gives every object its one best track, and counts how much of the video they were together. It shows how
              well the numbers stay the same, so it is the important value for a tracker.
    """
    missed = false = switches = objects = boxes = 0
    last, together = {}, Counter()
    for frame in frames:
        real, found = truth.get(frame, []), tracks.get(frame, [])
        value = overlaps([box for _, box in real], [box for _, box in found])
        places = {track: j for j, (track, _) in enumerate(found)}
        keep = {i: places[last[thing]] for i, (thing, _) in enumerate(real) if last.get(thing) in places}
        pairs = pair_up(value, keep)
        for i, j in pairs.items():
            thing, track = real[i][0], found[j][0]
            switches += thing in last and last[thing] != track
            last[thing] = track
        for i, j in zip(*np.nonzero(value >= SAME_PLACE)):
            together[real[i][0], found[j][0]] += 1
        objects += len(real)
        boxes += len(found)
        missed += len(real) - len(pairs)
        false += len(found) - len(pairs)
    things, numbers = sorted({thing for thing, _ in together}), sorted({track for _, track in together})
    frames_together = np.array([[together[thing, track] for track in numbers] for thing in things]).reshape(len(things), len(numbers))
    best = int(frames_together[linear_sum_assignment(-frames_together)].sum())
    return {
        "objects": len({thing for frame in frames for thing, _ in truth.get(frame, [])}), "labels": objects,
        "missed": missed, "false": false, "switches": switches,
        "mota": round(1 - (missed + false + switches) / objects, 3) if objects else None,
        "idf1": round(2 * best / (objects + boxes), 3) if objects else None,
        "together": best, "boxes": boxes,            # kept, so that many videos can be added up
    }


def add_up(rows: list[dict]) -> dict:
    """One result for many videos. Long videos count more than short ones."""
    total = {key: sum(row[key] for row in rows) for key in ("objects", "labels", "missed", "false", "switches", "together", "boxes")}
    return {
        **total, "mota": round(1 - (total["missed"] + total["false"] + total["switches"]) / total["labels"], 3),
        "idf1": round(2 * total["together"] / (total["labels"] + total["boxes"]), 3),
    }


def describe(tracks: dict[int, list], fps: float) -> dict:
    """What can be said without the truth: how many tracks, how long are they, and how many are very short?"""
    lengths = Counter(track for found in tracks.values() for track, _ in found)
    seconds = [frames / fps for frames in lengths.values()]
    return {
        "tracks": len(lengths), "middle_seconds": round(float(np.median(seconds)), 1) if seconds else 0.0,
        "shorter_than_a_second": sum(value < 1 for value in seconds),
    }
