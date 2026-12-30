"""Train the leaf model on a GPU, and measure it on lab photos and on field photos.

1. Get the photos and split them by leaf.
2. Train a first model with lab photos only. It is measured and not kept: it shows why field photos are needed.
3. Train the second model with lab and field photos. This is the one that the app uses.
4. Choose the score limit for "not sure" on field photos that are not test photos.
5. Measure both models once on the test photos and save everything in weights/.

    python train.py                        about 25 minutes on one T4
    python train.py --trial                2 minutes of training, only to see that the code works
"""
import argparse
import json
import os
import random
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np

import training_data as data
from leaves import CLASSES

HERE = Path(__file__).resolve().parent
START_WEIGHTS = "yolo26s-cls.pt"
IMAGE_SIZE = 224
FIELD_COPIES = 4                     # there are few field photos, so each one is used four times per round
RIGHT_GOAL = 0.8                     # the app should be right in 8 of 10 answers that it gives


def train(name: str, folder: Path, minutes: float) -> Path:
    """Train for a fixed time. The val photos decide which round was the best."""
    from ultralytics import YOLO

    started = time.time()

    def report(trainer):
        right = float(trainer.metrics.get("metrics/accuracy_top1", 0))
        data.say(f"{name}: round {trainer.epoch + 1}, minute {(time.time() - started) / 60:.1f} of {minutes:g}, right on val {right:.3f}")

    model = YOLO(START_WEIGHTS)
    model.add_callback("on_fit_epoch_end", report)
    model.train(
        data=str(folder), time=minutes / 60, imgsz=IMAGE_SIZE, batch=128, workers=4, seed=data.SEED, flipud=0.5,
        plots=False, verbose=False, project=str(data.WORK / "runs"), name=name, exist_ok=True,
    )
    return Path(model.trainer.best)


def ask(weights: Path, photos: list) -> tuple[np.ndarray, list[str]]:
    """The scores of all classes for every photo, and the names of the classes."""
    from ultralytics import YOLO

    model, rows = YOLO(str(weights)), []
    for start in range(0, len(photos), 64):
        pictures = [data.open_photo(photo) for photo in photos[start:start + 64]]
        rows += [result.probs.data.cpu().numpy() for result in model.predict(pictures, imgsz=IMAGE_SIZE, batch=64, verbose=False)]
    return np.array(rows), [model.names[number] for number in range(len(model.names))]


def choose_limit(best_scores: np.ndarray, right: np.ndarray, goal: float = RIGHT_GOAL, least: float = 0.3) -> float:
    """The lowest score limit where the given answers are right often enough.

    A high limit gives few wrong answers, but also few answers. So at least `least` of the photos must get one. If no
    limit reaches the goal, the best of the allowed ones is used.
    """
    best = (0.0, 0.0)
    for limit in (percent / 100 for percent in range(20, 96)):
        answered = best_scores >= limit
        if answered.mean() < least:
            break
        share = float(right[answered].mean())
        if share >= goal:
            return limit
        best = max(best, (share, limit))
    return best[1]


def measure(scores: np.ndarray, names: list[str], photos: list, limit: float) -> dict:
    """How often is the answer right? Also with the score limit, and for each class."""
    truth = np.array([names.index(photo.label) for photo in photos])
    order = np.argsort(-scores, axis=1)
    right, answered = order[:, 0] == truth, scores.max(axis=1) >= limit
    classes = {}
    for number in sorted(set(truth.tolist())):
        mine = truth == number
        classes[names[number]] = {"photos": int(mine.sum()), "right": round(float(right[mine].mean()), 3)}
    return {
        "photos": len(photos), "right": round(float(right.mean()), 3), "in_best_three": round(float((order[:, :3] == truth[:, None]).any(axis=1).mean()), 3),
        "answered": round(float(answered.mean()), 3), "right_when_answered": round(float(right[answered].mean()), 3) if answered.any() else None,
        "classes": classes,
    }


def save_samples(photos: list, count: int = 4):
    """Lab test photos, so a visitor can try the app at once. Each one has a different plant."""
    folder, plants = HERE / "samples", set()
    folder.mkdir(exist_ok=True)
    for photo in random.Random(data.SEED).sample(photos, len(photos)):
        plant, _, cause = CLASSES[photo.label]
        if plant in plants or (cause is None) != (len(plants) == count - 1):         # three ill leaves, then a healthy one
            continue
        plants.add(plant)
        (folder / f"sample-{len(plants)}.jpg").write_bytes(photo.read())
        if len(plants) == count:
            return


def machine() -> str:
    import torch
    import ultralytics

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return f"{gpu}, PyTorch {torch.__version__}, Ultralytics {ultralytics.__version__}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, nargs=2, default=(6, 12), metavar=("LAB", "BOTH"), help="training time of the two models")
    parser.add_argument("--trial", action="store_true", help="a very short training, only to test the code")
    options = parser.parse_args()
    minutes = (1, 1) if options.trial else options.minutes
    started = time.time()
    data.WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(data.WORK)                  # Ultralytics saves the start weights in the current folder

    data.say("step 1 of 5, photos")
    lab_rest, lab_test = data.load_lab()
    lab_rest, lab_val = data.split_by_leaf(lab_rest, data.VAL_PER_CLASS)
    lab_train = data.at_most(lab_rest, data.LAB_PER_CLASS)
    field_rest, field_test = data.load_field()
    field_rest = random.Random(data.SEED).sample(field_rest, len(field_rest))
    cut = round(len(field_rest) * data.FIELD_VAL_PART)
    field_val = field_rest[:cut]
    field_train = data.without_look_alikes(field_rest[cut:], field_val)
    counts = {
        "lab": {"train": len(lab_train), "val": len(lab_val), "test": len(lab_test)},
        "field": {"train": len(field_train), "val": len(field_val), "test": len(field_test)},
    }
    data.say(f"photos: {counts}")
    lab_folder, both_folder = data.WORK / "lab", data.WORK / "both"
    for folder in (lab_folder, both_folder):
        shutil.rmtree(folder, ignore_errors=True)
        data.write(lab_train, folder / "train")
        data.write(lab_val, folder / "val")
    data.write(field_train, both_folder / "train", FIELD_COPIES)
    data.write(field_val, both_folder / "val")

    data.say(f"step 2 of 5, training with lab photos only, {minutes[0]:g} minutes")
    lab_weights = train("lab", lab_folder, minutes[0])
    data.say(f"step 3 of 5, training with lab and field photos, {minutes[1]:g} minutes")
    weights = train("both", both_folder, minutes[1])

    data.say("step 4 of 5, choosing the score limit on the field val photos")
    scores, names = ask(weights, field_val)
    truth = np.array([names.index(photo.label) for photo in field_val])
    limit = choose_limit(scores.max(axis=1), scores.argmax(axis=1) == truth)

    data.say(f"step 5 of 5, measuring once on the test photos with score limit {limit}")
    tests = {"lab": lab_test, "field": field_test}
    result = {
        "date": date.today().isoformat(), "machine": machine(), "start_weights": START_WEIGHTS, "image_size": IMAGE_SIZE, "minutes": list(minutes),
        "trial": options.trial, "photos": counts, "limit": limit,
        "test": {name: measure(*ask(weights, photos), photos, limit) for name, photos in tests.items()},
        "test_of_the_model_without_field_photos": {name: measure(*ask(lab_weights, photos), photos, limit) for name, photos in tests.items()},
    }
    folder = HERE / "weights"
    folder.mkdir(exist_ok=True)
    shutil.copy(weights, folder / "best.pt")
    (folder / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    save_samples(lab_test)
    for title, tests in (("lab photos only", result["test_of_the_model_without_field_photos"]), ("lab and field photos", result["test"])):
        for name, row in tests.items():
            data.say(f"RESULT trained with {title}, tested on {name}: {json.dumps({key: value for key, value in row.items() if key != 'classes'})}")
    data.say(f"weights {(folder / 'best.pt').stat().st_size / 1e6:.1f} MB, {(time.time() - started) / 60:.0f} minutes in total")


if __name__ == "__main__":
    main()
