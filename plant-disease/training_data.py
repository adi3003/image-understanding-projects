"""Get the leaf photos and split them, so that no leaf is in both the training and the test.

Lab photos:   PlantVillage, one leaf on a plain table, CC BY-SA 3.0.
Field photos: PlantDoc, leaves in gardens and fields, collected from the internet by its authors, CC BY 4.0.
"""
import io
import json
import os
import random
import shutil
import tempfile
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

WORK = Path(tempfile.gettempdir()) / "plant-disease"         # downloads and training files, not part of the repository
LAB = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/"
FIELD = "https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/refs/heads/master"
SEED = 0
LAB_PER_CLASS = 400                  # lab photos of one class look alike, so more of them teach little
VAL_PER_CLASS = 30
FIELD_VAL_PART = 0.15
LOOK_ALIKE_BITS = 26                 # two pictures count as look-alikes when at most this many of 256 bits differ

# The folder names of PlantDoc -> the names of the same classes in PlantVillage.
FIELD_CLASSES = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


@dataclass
class Photo:
    name: str
    label: str
    read: Callable[[], bytes]
    leaf: str = ""                   # photos of the same leaf have the same value


def say(text: str):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def fetch(url: str, path: Path, attempts: int = 4) -> Path:
    """Download a file once. Tries again if the network fails."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-download/1.0"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply, open(f"{path}.part", "wb") as file:
                total, done, shown = reply.length or 0, 0, 0
                while block := reply.read(1 << 20):
                    file.write(block)
                    done += len(block)
                    if done - shown >= 300e6:
                        shown = done
                        say(f"downloading {path.name}: {done / 1e6:.0f}{f' of {total / 1e6:.0f}' if total else ''} MB")
                if total and done < total:
                    raise OSError(f"{url} stopped before the end")
            os.replace(f"{path}.part", path)
            return path
        except (OSError, HTTPException):     # also when the connection stops in the middle
            if attempt == attempts - 1:
                raise
            time.sleep(5 * attempt + 2)


def open_photo(photo: Photo) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(photo.read()))).convert("RGB")


# ---------- Which photos show the same leaf? ----------

def leaf_of(path: str, leaf_map: dict[str, list[str]]) -> str:
    """Find the leaf number of a lab photo. The authors of PlantVillage published a list with these numbers.

    'raw/color/Potato___healthy/<id>___RS_HL 1816.JPG' is in the list as 'rs_hl 1816'. A few photos are not in the
    list. They count as a leaf of their own.
    """
    label, name = PurePosixPath(path).parts[-2:]
    key = name.rsplit(".", 1)[0].split("___")[-1].split("copy")[0].strip().lower()
    leaves = leaf_map.get(key, [])
    if len(leaves) == 1:
        return leaves[0]
    return next((leaf for leaf in leaves if label in leaf), f"no number: {label} {key}")


def split_by_leaf(photos: list[Photo], per_class: int) -> tuple[list[Photo], list[Photo]]:
    """Take about `per_class` photos of each class away, always whole leaves. Returns (the rest, the taken ones)."""
    by_label = {}
    for photo in photos:
        by_label.setdefault(photo.label, {}).setdefault(photo.leaf, []).append(photo)
    rest, taken = [], []
    for label in sorted(by_label):
        leaves = sorted(by_label[label])
        random.Random(SEED).shuffle(leaves)
        count = 0
        for number, leaf in enumerate(leaves):
            group = by_label[label][leaf]
            if count < per_class and number < len(leaves) - 1:       # always leave at least one leaf for the training
                taken += group
                count += len(group)
            else:
                rest += group
    return rest, taken


def at_most(photos: list[Photo], per_class: int) -> list[Photo]:
    """A random choice of at most `per_class` photos of each class."""
    chosen, counts = [], {}
    for photo in random.Random(SEED).sample(photos, len(photos)):
        if counts.get(photo.label, 0) < per_class:
            counts[photo.label] = counts.get(photo.label, 0) + 1
            chosen.append(photo)
    return chosen


# ---------- Look-alikes in the field photos ----------

def fingerprint(data: bytes) -> np.ndarray:
    """256 yes/no answers: is this spot brighter than the spot to its left? Similar pictures give similar answers."""
    small = np.asarray(Image.open(io.BytesIO(data)).convert("L").resize((17, 16)), dtype=np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def without_look_alikes(photos: list[Photo], others: list[Photo]) -> list[Photo]:
    """Leave out photos that look almost the same as one of the others. The internet has many copies of one photo."""
    if not photos or not others:
        return photos
    with ThreadPoolExecutor(8) as pool:
        a = np.array(list(pool.map(lambda photo: fingerprint(photo.read()), photos)))
        b = np.array(list(pool.map(lambda photo: fingerprint(photo.read()), others)))
    return [photo for photo, marks in zip(photos, a) if (marks != b).sum(axis=1).min() > LOOK_ALIKE_BITS]


# ---------- Load everything ----------

def load_lab() -> tuple[list[Photo], list[Photo]]:
    """The lab photos for training and test, with the split of the PlantVillage authors."""
    archive = ZipFile(fetch(LAB + "data.zip", WORK / "data/plantvillage.zip"))
    leaf_map = json.loads(fetch(LAB + "leaf_grouping/leaf-map.json", WORK / "data/leaf-map.json").read_text(encoding="utf-8"))
    names = set(archive.namelist())
    folder = next(name for name in names if "raw/color/" in name).split("raw/color/")[0]     # the ZIP may have an outer folder
    parts = []
    for part in ("train", "test"):
        lines = fetch(f"{LAB}splits/color_{part}.txt", WORK / f"data/{part}.txt").read_text(encoding="utf-8").splitlines()
        paths = [line.strip() for line in lines if folder + line.strip() in names]
        if len(paths) < 5000:
            raise RuntimeError(f"Only {len(paths)} {part} photos were found. The dataset looks different than expected.")
        parts.append([Photo(path, path.split("/")[-2], lambda name=folder + path: archive.read(name), leaf_of(path, leaf_map)) for path in paths])
    train, test = parts
    test_leaves = {photo.leaf for photo in test}
    return [photo for photo in train if photo.leaf not in test_leaves], test


def is_readable(photo: Photo) -> bool:
    try:
        open_photo(photo)
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def load_field() -> tuple[list[Photo], list[Photo]]:
    """The field photos for training and test. Training photos that look like a test photo are left out."""
    archive = ZipFile(fetch(FIELD, WORK / "data/plantdoc.zip"))
    parts = {"train": [], "test": []}
    for name in sorted(archive.namelist()):
        path = PurePosixPath(name)
        if len(path.parts) == 4 and path.parts[1] in parts and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            photo = Photo("/".join(path.parts[1:]), FIELD_CLASSES[path.parts[2]], lambda name=name: archive.read(name))
            if is_readable(photo):
                parts[path.parts[1]].append(photo)
    if not parts["train"] or not parts["test"]:
        raise RuntimeError("The field photos were not found. The dataset looks different than expected.")
    return without_look_alikes(parts["train"], parts["test"]), parts["test"]


def write(photos: list[Photo], folder: Path, copies: int = 1):
    """Save photos in one folder per class, as Ultralytics needs them. `copies` makes a small group count more."""
    def save(item):
        number, photo = item
        target = folder / photo.label
        target.mkdir(parents=True, exist_ok=True)
        picture = open_photo(photo)
        picture.thumbnail((400, 400))        # the model sees 224 pixels, so larger files only cost time
        first = target / f"{folder.name}-{'field' if not photo.leaf else 'lab'}-{number}.jpg"
        picture.save(first, quality=92)
        for copy in range(1, copies):
            shutil.copy(first, first.with_name(f"{first.stem}-{copy}.jpg"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, enumerate(photos)))
