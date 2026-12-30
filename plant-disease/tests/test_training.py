"""Tests for the splits, the score limit and the numbers. Nothing is downloaded or trained."""
import io

import numpy as np
import pytest
from PIL import Image

import train
import training_data as data
from leaves import CLASSES


def picture(seed: int, size=(64, 64), noise=0) -> bytes:
    """A picture of random soft spots. The same seed gives the same picture."""
    spots = Image.fromarray(np.random.default_rng(seed).integers(0, 255, (8, 8), dtype=np.uint8)).resize(size, Image.Resampling.BICUBIC)
    pixels = np.asarray(spots, dtype=int) + np.random.default_rng(99).integers(-noise, noise + 1, size[::-1])
    file = io.BytesIO()
    Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).convert("RGB").save(file, "PNG")
    return file.getvalue()


def photo(name, label="Apple___healthy", leaf="", seed=0, **options):
    return data.Photo(name, label, lambda: picture(seed, **options), leaf)


def test_leaf_numbers():
    leaf_map = {"rs_hl 1816": ["Potato___healthy:::3.0"], "rutg._hl 5": ["Peach___healthy:::9.0"], "x 1": ["Apple___healthy:::1.0", "Peach___healthy:::2.0"]}
    assert data.leaf_of("raw/color/Potato___healthy/0a1b___RS_HL 1816.JPG", leaf_map) == "Potato___healthy:::3.0"
    assert data.leaf_of("raw/color/Potato___healthy/0a1b___RS_HL 1816 copy 2.jpg", leaf_map) == "Potato___healthy:::3.0"
    assert data.leaf_of("raw/color/Peach___healthy/0a1b___X 1.JPG", leaf_map) == "Peach___healthy:::2.0"
    assert data.leaf_of("raw/color/Peach___healthy/0a1b___Y 7.JPG", leaf_map) == "no number: Peach___healthy y 7"
    assert data.leaf_of("raw/color/Peach___healthy/0a1b___Rutg._HL 5 copy.JPG", leaf_map) == "Peach___healthy:::9.0"


def test_photos_of_one_leaf_stay_together():
    photos = [photo(f"{label}-{leaf}-{i}", label, f"{label}{leaf}") for label in "AB" for leaf in range(20) for i in range(3)]
    rest, taken = data.split_by_leaf(photos, per_class=10)
    assert not {item.leaf for item in rest} & {item.leaf for item in taken}
    assert len(rest) + len(taken) == 120
    assert [sum(item.label == label for item in taken) for label in "AB"] == [12, 12]        # whole leaves: 4 x 3 photos


def test_a_class_with_one_leaf_stays_in_the_training():
    rest, taken = data.split_by_leaf([photo("a", "A", "one"), photo("b", "A", "one")], per_class=5)
    assert len(rest) == 2 and taken == []


def test_at_most():
    photos = [photo(str(i), "A") for i in range(50)] + [photo(str(i), "B") for i in range(3)]
    chosen = data.at_most(photos, 10)
    assert sorted(item.label for item in chosen) == ["A"] * 10 + ["B"] * 3
    assert chosen == data.at_most(photos, 10)


def test_look_alikes_are_left_out():
    test = [photo("test", seed=1)]
    copies = [photo("smaller", seed=1, size=(40, 40)), photo("noisy", seed=1, noise=4)]
    others = [photo(f"other {seed}", seed=seed) for seed in range(2, 12)]
    assert data.without_look_alikes(copies + others, test) == others


def test_field_names_fit_the_table():
    assert len(data.FIELD_CLASSES) == 28 == len(set(data.FIELD_CLASSES.values()))
    assert set(data.FIELD_CLASSES.values()) <= set(CLASSES)


def test_write_makes_one_folder_per_class(tmp_path):
    data.write([photo("a", "A", "leaf 1"), photo("b", "B", seed=3)], tmp_path / "train", copies=2)
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.jpg")) == [
        "train/A/train-lab-0-1.jpg", "train/A/train-lab-0.jpg", "train/B/train-field-1-1.jpg", "train/B/train-field-1.jpg",
    ]


def test_score_limit():
    scores = np.array([0.95, 0.9, 0.85, 0.8, 0.75, 0.45, 0.4, 0.35, 0.3, 0.25])
    right = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    # From 0.45 on: 4 of 6 right. Above 0.45 five answers are left, and 4 of 5 is exactly the goal.
    assert train.choose_limit(scores, right, goal=0.8) == pytest.approx(0.46)
    # The goal of 100% needs a limit above 0.75, and then 4 of 10 photos still get an answer.
    assert train.choose_limit(scores, right, goal=1.0) == pytest.approx(0.76)


def test_score_limit_when_the_goal_cannot_be_reached():
    scores, right = np.array([0.9, 0.8, 0.7, 0.6]), np.array([False, True, False, False])
    limit = train.choose_limit(scores, right, goal=0.8)
    assert 0.7 < limit <= 0.8                # one of two is right, better than one of three or four


def test_measure():
    names = ["A", "B", "C", "D"]
    scores = np.array([[0.7, 0.1, 0.1, 0.1], [0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.2, 0.1], [0.05, 0.15, 0.1, 0.7]])
    photos = [photo("1", "A"), photo("2", "A"), photo("3", "D"), photo("4", "B")]
    row = train.measure(scores, names, photos, limit=0.5)
    assert (row["photos"], row["right"], row["answered"], row["right_when_answered"]) == (4, 0.5, 0.5, 0.5)
    assert row["in_best_three"] == 0.75                          # only photo 3 has its class in the last place
    assert row["classes"] == {"A": {"photos": 2, "right": 1.0}, "B": {"photos": 1, "right": 0.0}, "D": {"photos": 1, "right": 0.0}}
