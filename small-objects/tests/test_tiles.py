"""Tests for cutting a photo into tiles and joining the boxes. The expected values are worked out by hand."""
import numpy as np
import pytest

import tiles


def box(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def found(corners, score=0.9, cut=False, label="small"):
    return {"label": label, "score": score, "corners": corners, "cut": cut}


@pytest.mark.parametrize("length, tile, expected", [
    (800, 1024, [0]),
    (1024, 1024, [0]),
    (3840, 1024, [0, 819, 1638, 2457, 2816]),
    (1100, 1024, [0, 76]),
])
def test_where_tiles_start(length, tile, expected):
    assert tiles.starts(length, tile) == expected


@pytest.mark.parametrize("width, height, tile", [(3840, 2160, 1024), (3840, 2160, 512), (5000, 700, 1024), (300, 200, 512)])
def test_tiles_cover_every_pixel_and_overlap(width, height, tile):
    areas = tiles.make_tiles(width, height, tile)
    covered = np.zeros((height, width), dtype=bool)
    for left, top, right, bottom in areas:
        assert 0 <= left < right <= width and 0 <= top < bottom <= height
        covered[top:bottom, left:right] = True
    assert covered.all()
    columns = sorted({(left, right) for left, _, right, _ in areas})
    for (_, right), (next_left, _) in zip(columns, columns[1:]):
        assert right - next_left >= tile * tiles.OVERLAP - 1


def test_a_4k_photo_needs_15_tiles():
    assert len(tiles.make_tiles(3840, 2160, 1024)) == 15


def test_only_inner_borders_cut_a_vehicle():
    corner_tile = (0, 0, 1024, 1024)
    assert not tiles.is_cut(box(0, 0, 50, 20), corner_tile, 3840, 2160)              # the edge of the photo itself
    assert tiles.is_cut(box(980, 100, 1024, 120), corner_tile, 3840, 2160)
    assert tiles.is_cut(box(300, 1000, 320, 1023), corner_tile, 3840, 2160)
    assert not tiles.is_cut(box(500, 500, 550, 520), corner_tile, 3840, 2160)
    assert tiles.is_cut(box(819, 100, 850, 120), (819, 0, 1843, 1024), 3840, 2160)


def test_shared_part():
    whole = box(0, 0, 100, 40)
    assert tiles.shared_part(whole, whole) == pytest.approx(1)
    assert tiles.shared_part(whole, box(0, 0, 50, 40)) == pytest.approx(1)           # half a car on the whole car
    assert tiles.shared_part(whole, box(50, 0, 150, 40)) == pytest.approx(0.5)
    assert tiles.shared_part(whole, box(100, 0, 200, 40)) == pytest.approx(0)


def test_the_whole_box_wins_over_a_cut_one():
    whole, half = found(box(0, 0, 100, 40), score=0.5), found(box(0, 0, 45, 40), score=0.95, cut=True)
    assert tiles.join([half, whole]) == [whole]


def test_the_same_vehicle_in_two_tiles_counts_once():
    a, b = found(box(0, 0, 100, 40), score=0.7), found(box(3, 1, 102, 41), score=0.8, label="large")
    assert tiles.join([a, b]) == [b]


def test_cars_parked_side_by_side_at_an_angle_stay_apart():
    # Upright boxes around these two cars would overlap. The turned boxes do not.
    turn = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    car = np.array(box(0, 0, 90, 36)) @ turn.T
    neighbour = np.array(box(0, 44, 90, 80)) @ turn.T
    assert len(tiles.join([found(car.tolist()), found(neighbour.tolist())])) == 2


def test_length_as_the_model_sees_it():
    assert tiles.model_view([found(box(0, 0, 80, 30)), found(box(0, 0, 30, 60)), found(box(0, 0, 30, 100))], 0.5) == 40
    assert tiles.model_view([], 1) is None
