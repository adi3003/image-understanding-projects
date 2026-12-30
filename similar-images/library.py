"""The photo library: it keeps the photos and their vectors, finds similar ones and groups doubles. No model is needed here."""
import sqlite3
import threading
from pathlib import Path

import numpy as np


def to_length_one(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1. Then the similarity of two photos is simply the dot product of their vectors."""
    return (vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)).astype(np.float32)


def find_groups(vectors: np.ndarray, limit: float) -> list[list[int]]:
    """Put photos together that are at least this similar. If A is like B and B is like C, all three are one group."""
    leader = list(range(len(vectors)))

    def top(number: int) -> int:
        while leader[number] != number:
            number = leader[number]
        return number

    for number in range(len(vectors)):
        for other in np.flatnonzero(vectors[number + 1:] @ vectors[number] >= limit) + number + 1:
            a, b = sorted((top(number), top(int(other))))
            leader[b] = a
    groups = {}
    for number in range(len(vectors)):
        groups.setdefault(top(number), []).append(number)
    return [group for group in groups.values() if len(group) > 1]


class Library:
    """The photos in one SQLite file. The vectors are also kept in memory, so a search is one matrix multiplication."""

    def __init__(self, path: str | Path = ":memory:"):
        self.lock = threading.RLock()
        self.open(path)

    def open(self, path: str | Path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS photos (id INTEGER PRIMARY KEY, digest TEXT UNIQUE, name TEXT, picture BLOB, vector BLOB)")
        rows = self.db.execute("SELECT id, name, vector FROM photos ORDER BY id").fetchall()
        self.ids = [row[0] for row in rows]
        self.names = [row[1] for row in rows]
        self.vectors = np.array([np.frombuffer(row[2], dtype=np.float32) for row in rows], dtype=np.float32)

    def has(self, digest: str) -> bool:
        with self.lock:
            return self.db.execute("SELECT 1 FROM photos WHERE digest = ?", (digest,)).fetchone() is not None

    def add(self, digest: str, name: str, picture: bytes, vector: np.ndarray):
        with self.lock, self.db:         # "with self.db" saves everything, or nothing if there is an error
            try:
                cursor = self.db.execute("INSERT INTO photos (digest, name, picture, vector) VALUES (?, ?, ?, ?)", (digest, name, picture, vector.tobytes()))
            except sqlite3.IntegrityError:       # the same file was added at the same moment
                return
            self.ids.append(cursor.lastrowid)
            self.names.append(name)
            self.vectors = np.vstack([self.vectors, vector]) if len(self.vectors) else vector[None]

    def describe(self, number: int, score: float | None = None) -> dict:
        item = {"id": self.ids[number], "name": self.names[number]}
        return item if score is None else {**item, "score": round(float(score), 3)}

    def newest(self, count: int) -> list[dict]:
        with self.lock:
            return [self.describe(number) for number in range(len(self.ids) - 1, max(-1, len(self.ids) - 1 - count), -1)]

    def search(self, vector: np.ndarray, count: int) -> list[dict]:
        """The most similar photos, best first."""
        with self.lock:
            if not self.ids:
                return []
            scores = self.vectors @ vector
            return [self.describe(number, scores[number]) for number in np.argsort(-scores, kind="stable")[:count]]

    def doubles(self, limit: float) -> list[list[dict]]:
        with self.lock:
            return [[self.describe(number, self.vectors[number] @ self.vectors[group[0]]) for number in group] for group in find_groups(self.vectors, limit)]

    def picture(self, photo_id: int) -> bytes | None:
        with self.lock:
            row = self.db.execute("SELECT picture FROM photos WHERE id = ?", (photo_id,)).fetchone()
        return row[0] if row else None

    def remove(self, photo_id: int | None = None):
        """Take one photo out of the library, or all of them. The user's own files are never touched."""
        with self.lock, self.db:
            if photo_id is None:
                self.db.execute("DELETE FROM photos")
                self.ids, self.names, self.vectors = [], [], np.empty((0, 0), dtype=np.float32)
            elif photo_id in self.ids:
                self.db.execute("DELETE FROM photos WHERE id = ?", (photo_id,))
                number = self.ids.index(photo_id)
                del self.ids[number], self.names[number]
                self.vectors = np.delete(self.vectors, number, axis=0)
