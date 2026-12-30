"""Tests for the made camera movement."""
from moving_camera import move_boxes, window_place


def test_window_stays_inside_the_picture_and_moves():
    places = [window_place(frame / 25, 480, 270) for frame in range(500)]
    assert all(0 <= x <= 480 and 0 <= y <= 270 for x, y in places)
    assert places[0] == (240, 135)
    steps = [abs(b[0] - a[0]) for a, b in zip(places, places[1:])]
    assert max(steps) > 15 and max(x for x, _ in places) > 400 and min(x for x, _ in places) < 80


def test_labels_move_with_the_window():
    objects = [(1, [300, 200, 400, 300]), (2, [90, 200, 190, 300]), (3, [20, 200, 120, 300]), (4, [900, 900, 950, 950])]
    assert move_boxes(objects, (100, 50), 640, 480) == [
        (1, [200, 150, 300, 250]),           # completely inside
        (2, [0, 150, 90, 250]),              # a small part is cut off
    ]                                        # 3 is more than half outside, 4 is not in the window
