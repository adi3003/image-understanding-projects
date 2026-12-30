"""One YOLO model finds the objects. ByteTrack and BoT-SORT then get exactly the same boxes, so the comparison is fair."""
import threading
import time
from pathlib import Path

from fastapi import HTTPException

MODEL_DIR = Path(__file__).parent / "models"         # filled on first use, not part of the repository
MODEL_NAME = "yolo26s.pt"
LOWEST_SCORE = 0.1                   # very low, because both trackers also use weak boxes to keep a track alive
NAMES = {"bytetrack": "ByteTrack", "botsort": "BoT-SORT"}
KINDS = {"people": [0], "vehicles": [1, 2, 3, 5, 7], "birds": [14], "other animals": [15, 16, 17, 18, 19, 20, 21, 22, 23]}   # class numbers of COCO

loaded = {}
model_lock = threading.Lock()


def load_model():
    """Load the model once. Ultralytics downloads the weights if they are missing."""
    if "model" not in loaded:
        try:
            from ultralytics import YOLO
        except ImportError:
            raise HTTPException(503, "The YOLO library is not installed. Run: pip install -r requirements.txt")
        MODEL_DIR.mkdir(exist_ok=True)
        try:
            loaded["model"] = YOLO(str(MODEL_DIR / MODEL_NAME))
        except Exception as error:
            print(f"Could not load {MODEL_NAME}: {error}")
            raise HTTPException(503, "Could not get the model weights. Check your internet connection.")
    return loaded["model"]


def make_tracker(name: str):
    """A new tracker with the normal settings of Ultralytics."""
    from ultralytics.trackers import BOTSORT, BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    settings = IterableSimpleNamespace(**YAML.load(check_yaml(f"{name}.yaml")))
    return {"bytetrack": BYTETracker, "botsort": BOTSORT}[name](args=settings)


class Follower:
    """Follows the objects of one video with both trackers."""

    def __init__(self, kind: str):
        load_model()
        self.classes = KINDS[kind]
        self.trackers = {name: make_tracker(name) for name in NAMES}
        self.seconds = dict.fromkeys(NAMES, 0.0)

    def next(self, frame) -> dict[str, list]:
        """Find the objects in the next frame. Returns [(track number, box), ...] for each tracker."""
        with model_lock:
            result = load_model().predict(frame, conf=LOWEST_SCORE, classes=self.classes, verbose=False)[0]
        boxes, answers = result.boxes.cpu().numpy(), {}
        for name, tracker in self.trackers.items():
            clock = time.perf_counter()
            rows = tracker.update(boxes, frame)      # each row: left, top, right, bottom, track number, score, class, box number
            self.seconds[name] += time.perf_counter() - clock
            answers[name] = [(int(row[4]), [round(float(value), 1) for value in row[:4]]) for row in rows]
        return answers
