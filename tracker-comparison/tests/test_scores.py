"""Tests for the scores. All expected values are worked out by hand."""
import numpy as np
import pytest

import scores


def box(x, width=10):
    return [x, 0, x + width, 10]


def repeat(frames, *objects) -> dict:
    """The same objects in every one of these frames."""
    return {frame: list(objects) for frame in frames}


def check(truth, tracks):
    return scores.score(truth, tracks, sorted(truth))


def test_overlaps():
    value = scores.overlaps([box(0), box(100)], [box(0), box(5), box(50)])
    assert value == pytest.approx(np.array([[1, 1 / 3, 0], [0, 0, 0]]))
    assert scores.overlaps([], [box(0)]).shape == (0, 1)


def test_perfect_tracks():
    truth = repeat(range(1, 6), (1, box(0)), (2, box(50)))
    row = check(truth, repeat(range(1, 6), (70, box(0)), (30, box(50))))         # the numbers themselves do not matter
    assert (row["objects"], row["missed"], row["false"], row["switches"], row["mota"], row["idf1"]) == (2, 0, 0, 0, 1, 1)


def test_object_gets_a_new_number():
    truth = repeat(range(1, 11), (1, box(0)))
    row = check(truth, {**repeat(range(1, 7), (1, box(0))), **repeat(range(7, 11), (2, box(0)))})
    assert (row["switches"], row["missed"], row["false"]) == (1, 0, 0)
    assert row["mota"] == 0.9                # 1 mistake for 10 labels
    assert row["idf1"] == 0.6                # the best number was there for 6 of 10 frames


def test_a_new_number_after_a_gap_is_also_a_change():
    truth = repeat(range(1, 11), (1, box(0)))
    row = check(truth, {**repeat(range(1, 4), (1, box(0))), **repeat(range(8, 11), (2, box(0)))})
    assert (row["switches"], row["missed"]) == (1, 4)


def test_missed_objects_and_false_boxes():
    truth = repeat(range(1, 11), (1, box(0)))
    tracks = {**repeat(range(1, 6), (1, box(0))), **repeat(range(6, 9), (1, box(0)), (2, box(200)))}
    row = check(truth, tracks)
    assert (row["missed"], row["false"], row["switches"]) == (2, 3, 0)
    assert row["mota"] == 0.5
    assert row["idf1"] == round(2 * 8 / (10 + 11), 3)


def test_two_objects_swap_their_numbers():
    truth = repeat(range(1, 11), (1, box(0)), (2, box(50)))
    row = check(truth, {**repeat(range(1, 6), (1, box(0)), (2, box(50))), **repeat(range(6, 11), (2, box(0)), (1, box(50)))})
    assert (row["switches"], row["mota"], row["idf1"]) == (2, 0.9, 0.5)


def test_a_pair_stays_together_while_it_overlaps():
    # In frame 2 a new track lies better on the object, but the old one is still good enough (IoU 0.67).
    row = check(repeat([1, 2], (1, box(0))), {1: [(1, box(0))], 2: [(1, box(2)), (2, box(0))]})
    assert (row["switches"], row["false"]) == (0, 1)


def test_one_track_cannot_follow_two_objects():
    # Track 5 first follows object 1, then object 2. When both are there, it still counts for only one of them.
    truth = {1: [(1, box(0))], 2: [(2, box(0))], 3: [(1, box(1)), (2, box(0))]}
    row = check(truth, repeat([1, 2, 3], (5, box(0))))
    assert (row["missed"], row["false"], row["switches"]) == (1, 0, 0)


def test_nothing_found():
    row = check(repeat([1, 2], (1, box(0))), {})
    assert (row["missed"], row["mota"], row["idf1"]) == (2, 0, 0)


def test_many_videos_are_added_up():
    good = check(repeat(range(1, 31), (1, box(0))), repeat(range(1, 31), (1, box(0))))
    bad = check(repeat(range(1, 11), (1, box(0))), {})
    total = scores.add_up([good, bad])
    assert (total["objects"], total["labels"], total["missed"]) == (2, 40, 10)
    assert total["mota"] == 0.75 and total["idf1"] == round(2 * 30 / (40 + 30), 3)


def test_describe():
    tracks = {**repeat(range(1, 11), (1, box(0)), (2, box(50))), **repeat(range(11, 51), (1, box(0)))}
    assert scores.describe(tracks, fps=25) == {"tracks": 2, "middle_seconds": 1.2, "shorter_than_a_second": 1}
    assert scores.describe({}, fps=25) == {"tracks": 0, "middle_seconds": 0.0, "shorter_than_a_second": 0}


def test_label_file():
    truth = scores.read_truth("1,1,1340,565,204,164,1,-1,-1,-1\n1,2,10,20,30,40,1,-1,-1,-1\n\n3,1,5,5,10,10\n")
    assert truth == {1: [(1, [1340, 565, 1544, 729]), (2, [10, 20, 40, 60])], 3: [(1, [5, 5, 15, 15])]}
    assert scores.read_truth(scores.write_truth(truth)) == truth


@pytest.mark.parametrize("text", ["frame,id,x,y,w,h", "1,2,3", "1;2;3;4;5;6"])
def test_wrong_label_file(text):
    with pytest.raises(ValueError, match="Line 1"):
        scores.read_truth(text)
