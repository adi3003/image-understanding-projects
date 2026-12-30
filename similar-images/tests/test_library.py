"""Tests for the photo library: searching, grouping doubles, and keeping the photos after a restart."""
import numpy as np
import pytest

import library


def test_length_one():
    assert np.linalg.norm(library.to_length_one(np.array([3.0, 4.0]))) == pytest.approx(1)
    assert library.to_length_one(np.array([[3.0, 4.0], [0.0, 2.0]])) == pytest.approx(np.array([[0.6, 0.8], [0, 1]]))


def test_groups_of_doubles():
    angle = lambda degrees: [np.cos(np.radians(degrees)), np.sin(np.radians(degrees))]
    # 0 and 10 degrees are close (0.985), 10 and 20 too. 0 and 20 are not (0.940), but all three are one group.
    vectors = np.array([angle(0), angle(90), angle(10), angle(180), angle(20), angle(91)])
    assert library.find_groups(vectors, 0.98) == [[0, 2, 4], [1, 5]]
    assert library.find_groups(vectors, 0.9999) == []
    assert library.find_groups(vectors[:1], 0.5) == []


def test_library_is_still_there_after_a_restart(tmp_path):
    file = tmp_path / "library.db"
    first = library.Library(file)
    first.add("d1", "one.jpg", b"picture", np.array([1, 0], dtype=np.float32))
    first.add("d2", "two.jpg", b"picture", np.array([0, 1], dtype=np.float32))
    first.db.close()
    second = library.Library(file)
    assert [item["name"] for item in second.search(np.array([0.1, 0.9], dtype=np.float32), 5)] == ["two.jpg", "one.jpg"]
    second.db.close()
