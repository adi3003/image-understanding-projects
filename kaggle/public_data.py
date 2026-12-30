"""Download the public test data of the five projects. Nothing here needs a login, a key or a payment.

Every load function returns the data in memory or a folder with the files. Downloads are kept, so a second run is fast.
"""
import io
import json
import os
import random
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

DATA = Path(tempfile.gettempdir()) / "image-understanding-data"
PETS = "https://thor.robots.ox.ac.uk/pets/"                                                                  # CC BY-SA 4.0
DRONE = "https://zenodo.org/records/21728430/files/test.zip?download=1"                                       # CC BY 4.0
CALTECH = "https://data.caltech.edu/api/records/mzrjq-6wc02/files/caltech-101.zip/content"                    # CC BY 4.0
PIGEONS = "https://zenodo.org/records/7038391/files/data.zip?download=1"                                      # CC BY 4.0
FREE_PHOTOS = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/"             # CC0 and public domain
SEED = 0


def ask(url: str, headers: dict | None = None, attempts: int = 6) -> tuple[bytes, dict]:
    """Read a URL. Returns the data and the headers. Waits and tries again when the network fails or the server is busy."""
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-download/1.0", **(headers or {})})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.read(), reply.headers
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
            wait = error.headers.get("Retry-After", "")
            time.sleep(min(60, int(wait)) if wait.isdigit() else 5 * attempt + 5)
        except (OSError, HTTPException):     # also when the connection stops in the middle
            if attempt == attempts - 1:
                raise
            time.sleep(5 * attempt + 2)


def fetch(url: str, name: str) -> Path:
    """Download a large file once, straight to the disk."""
    path = DATA / name
    if path.exists():
        return path
    DATA.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-download/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply, open(f"{path}.part", "wb") as file:
                total, done = reply.length or 0, 0
                while block := reply.read(1 << 20):
                    file.write(block)
                    done += len(block)
            if total and done < total:
                raise OSError(f"{name} stopped before the end")
            os.replace(f"{path}.part", path)
            return path
        except (OSError, HTTPException):
            if attempt == 3:
                raise
            time.sleep(10 * attempt + 5)


def spread(items: list, count: int) -> list:
    """Take `count` items, evenly from the whole list."""
    count = min(count, len(items))
    return [items[i * len(items) // count] for i in range(count)]


# ---------- Background removal ----------

def load_pets(count: int = 200) -> list[dict]:
    """Photos of cats and dogs, and for each pixel: 1 is the animal, 2 is background, 3 is not classified."""
    marks = {}
    with tarfile.open(fetch(PETS + "annotations.tar.gz", "pets-annotations.tar.gz")) as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if path.parent.name == "trimaps" and path.suffix == ".png" and not path.name.startswith("."):
                marks[path.stem] = archive.extractfile(member).read()
    wanted = spread(sorted(marks), count + 10)       # the names start with the breed, so all breeds are in it
    chosen = set(wanted)
    photos = {}
    with tarfile.open(fetch(PETS + "images.tar.gz", "pets-images.tar.gz")) as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if path.stem in chosen and path.suffix == ".jpg":
                photos[path.stem] = archive.extractfile(member).read()
    random.Random(SEED).shuffle(wanted)              # so that the first 30 are also a mix of all breeds
    good = [name for name in wanted if photos.get(name, b"").startswith(b"\xff\xd8")]      # a few files are not really JPEG
    return [{"name": f"{name}.jpg", "photo": photos[name], "marks": marks[name]} for name in good[:count]]


def load_free_photos() -> dict[str, bytes]:
    """Three photos that anybody may use for anything: a cat, a cup of coffee and a rocket."""
    return {name: ask(FREE_PHOTOS + name)[0] for name in ("chelsea.png", "coffee.png", "rocket.jpg")}


# ---------- Small objects ----------

class RemoteFile(io.RawIOBase):
    """Reads parts of a file on a server. With it, ZipFile can read the table of contents without the whole 3 GB."""

    def __init__(self, url: str):
        self.url, self.place = url, 0
        self.size = int(ask(url, {"Range": "bytes=0-0"})[1]["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.place

    def seek(self, offset, origin=io.SEEK_SET):
        self.place = {io.SEEK_SET: 0, io.SEEK_CUR: self.place, io.SEEK_END: self.size}[origin] + offset
        return self.place

    def readinto(self, buffer):
        data = self.part(self.place, len(buffer))
        buffer[:len(data)] = data
        self.place += len(data)
        return len(data)

    def part(self, start: int, length: int) -> bytes:
        end = min(start + length, self.size) - 1
        if end < start:
            return b""
        return ask(self.url, {"Range": f"bytes={start}-{end}"})[0]

    def member(self, info) -> bytes:
        """One file of the ZIP with a single request."""
        data = self.part(info.header_offset, 30 + 2 * len(info.filename.encode()) + 500 + info.compress_size)
        begin = 30 + int.from_bytes(data[26:28], "little") + int.from_bytes(data[28:30], "little")       # after the name and the extra field
        content = data[begin:begin + info.compress_size]
        return zlib.decompress(content, -15) if info.compress_type == ZIP_DEFLATED else content


def load_drone(count: int = 30) -> list[dict]:
    """4K photos from a drone with a box around every vehicle. Only these photos are downloaded, not the whole dataset."""
    DATA.mkdir(parents=True, exist_ok=True)
    remote = RemoteFile(DRONE)
    members = {info.filename: info for info in ZipFile(io.BufferedReader(remote, 1 << 20)).infolist()}
    labels = json.loads(remote.member(members["test/coco_annotations.json"]))
    kinds = {row["id"]: row["name"] for row in labels["categories"]}
    boxes = {}
    for row in labels["annotations"]:
        left, top, width, height = row["bbox"]
        boxes.setdefault(row["image_id"], []).append((kinds[row["category_id"]], [left, top, left + width, top + height]))
    images = spread(sorted((row for row in labels["images"] if row["id"] in boxes), key=lambda row: row["file_name"]), count)

    def load(row):
        name = PurePosixPath(row["file_name"]).name
        path = DATA / f"drone-{name}"
        if not path.exists():
            data = remote.member(members[f"test/images/{name}"])
            path.write_bytes(data)
        return {"name": name, "photo": path.read_bytes(), "boxes": boxes[row["id"]]}

    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(load, images))


# ---------- Similar images ----------

def load_caltech() -> dict[str, list[tuple[str, bytes]]]:
    """12 photos of each of 99 kinds of things. The groups with faces and with random pictures are left out."""
    with ZipFile(fetch(CALTECH, "caltech-101.zip")) as outer:
        name = next(name for name in outer.namelist() if name.endswith("101_ObjectCategories.tar.gz") and "__MACOSX" not in name)
        inner = outer.read(name)
    groups = {}
    with tarfile.open(fileobj=io.BytesIO(inner)) as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            kind = path.parent.name
            if path.suffix.lower() == ".jpg" and not path.name.startswith(".") and kind not in ("Faces", "Faces_easy", "BACKGROUND_Google"):
                groups.setdefault(kind, []).append((path.name, archive.extractfile(member).read()))
    return {kind: spread(sorted(photos), 12) for kind, photos in sorted(groups.items())}


# ---------- Tracker comparison ----------

def load_pigeons() -> list[dict]:
    """Videos with 2, 3 or 4 pigeons, and the label file of each video."""
    folder = DATA / "pigeons"
    folder.mkdir(parents=True, exist_ok=True)
    videos = []
    with ZipFile(fetch(PIGEONS, "pigeons.zip")) as archive:
        names = [name for name in archive.namelist() if "__MACOSX" not in name]
        for name in sorted(names):
            path = PurePosixPath(name)
            if path.suffix != ".mp4" or path.stem[0] not in "234":
                continue
            truth = next((other for other in names if other.endswith(f"/{path.stem}/gt/gt.txt")), None)
            if truth is None:
                continue
            target = folder / path.name
            if not target.exists():
                target.write_bytes(archive.read(name))
            videos.append({"name": path.stem, "path": target, "truth": archive.read(truth).decode("utf-8")})
    return videos
