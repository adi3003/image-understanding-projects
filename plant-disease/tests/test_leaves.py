"""Tests for the class table and for the answer that the page shows."""
import pytest

import leaves


def scores(**given):
    """Scores for all 38 classes: 0, except the given ones."""
    return {name: given.get(name, 0.0) for name in leaves.CLASSES}


def test_table():
    assert len(leaves.CLASSES) == 38
    assert len({(plant, condition) for plant, condition, _ in leaves.CLASSES.values()}) == 38
    for name, (plant, condition, cause) in leaves.CLASSES.items():
        assert plant and condition
        assert (cause is None) == name.endswith("healthy") == (condition == "Healthy")


def test_sure_answer():
    answer = leaves.make_answer(scores(Apple___Apple_scab=0.9, Apple___Black_rot=0.07, Peach___healthy=0.03), limit=0.5)
    assert answer["sure"] and answer["plant"] == "Apple"
    assert [guess["condition"] for guess in answer["guesses"]] == ["Apple scab", "Black rot", "Healthy"]
    assert answer["guesses"][0] == {"plant": "Apple", "condition": "Apple scab", "cause": "fungus", "healthy": False, "score": 0.9}


def test_plant_is_clear_but_the_disease_is_not():
    answer = leaves.make_answer(scores(Tomato___Early_blight=0.4, Tomato___Late_blight=0.35, Potato___Early_blight=0.25), limit=0.5)
    assert not answer["sure"] and answer["plant"] == "Tomato"


def test_nothing_is_clear():
    answer = leaves.make_answer(scores(Tomato___Early_blight=0.3, Potato___Early_blight=0.3, Apple___healthy=0.4), limit=0.5)
    assert not answer["sure"] and answer["plant"] is None and len(answer["guesses"]) == 3


def test_the_limit_itself_is_enough():
    assert leaves.make_answer(scores(Grape___healthy=0.5), limit=0.5)["sure"]


def test_known_plants():
    known = leaves.plants()
    assert len(known) == 14 and sum(map(len, known.values())) == 38
    assert known["Potato"] == ["Early blight", "Late blight", "Healthy"]
