"""Test the five apps with real public data in a Kaggle notebook. Needs internet and a GPU, but no key.

    python kaggle/run_on_kaggle.py                         everything, about 20 minutes
    python kaggle/run_on_kaggle.py --only small-objects    one project (can be used more than once)
    python kaggle/run_on_kaggle.py --skip-install          the packages are already installed

plant-disease needs its trained weights: run kaggle/train_on_kaggle.py first in the same notebook. In a new notebook,
add trained-weights.zip as a dataset. Kaggle unpacks it, so give the script that folder:

    python kaggle/run_on_kaggle.py --weights /kaggle/input/trained-weights

Order: install the packages, run the light tests, start each app, make its samples, take pictures of its page, send it
real data and compare the answers with the labels, and at the end run the tests with the real models. Every wrong
answer is printed as: input, expected, got.

Everything that belongs in the repository (samples and screenshots) is in the folder "repository" of
image_understanding_output.zip. The numbers are in kaggle_results.json.

The last line is ALL DONE or FINISHED WITH ERRORS. A wrong answer of a model is not an error, it is part of the
numbers. An error is a crash, a failed test or a broken page.
"""
import argparse
import importlib
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import public_data

ROOT = Path(__file__).resolve().parent.parent
if not os.access(ROOT, os.W_OK):     # Kaggle datasets are read-only, and the samples are written next to main.py
    copy = Path("/kaggle/working") / ROOT.name
    shutil.copytree(ROOT, copy, dirs_exist_ok=True)      # copy again each time, so new code is used
    ROOT = copy
OUTPUT = ROOT / "kaggle_output"
PORTS = {"background-removal": 8701, "small-objects": 8702, "similar-images": 8703, "plant-disease": 8704, "tracker-comparison": 8705}
MISSES_TO_PRINT = 20                 # per project. All of them are in misses.json
LAST_START_MINUTES = 60              # no new project starts after this
results, misses, problems = {}, {}, []


# ---------- Small helpers ----------

def shell(command: str):
    print("$", command, flush=True)
    subprocess.run(command, shell=True, check=True, stdout=subprocess.DEVNULL)


def load_script(project: str, name: str):
    """Load <project>/<name>.py. All projects use the same file names, so the files of other projects are forgotten first."""
    folder = ROOT / project
    for old, module in list(sys.modules.items()):
        file = Path(getattr(module, "__file__", None) or "x")
        if file.parent.parent == ROOT and file.parent.name in PORTS and file.parent != folder:
            del sys.modules[old]
    sys.path[:] = [str(folder), *(path for path in sys.path if Path(path).name not in PORTS)]
    return importlib.import_module(name)


def ask_app(project: str, path: str, files: dict | None = None, accept: tuple = (200,), **form):
    """Send something to an app and return its answer. `accept` are the status codes that are not a crash."""
    import httpx

    reply = httpx.post(f"http://127.0.0.1:{PORTS[project]}/api/{path}", files=files, data=form, timeout=600)
    if reply.status_code not in accept:
        raise RuntimeError(f"{path} {[value[0] for value in (files or {}).values()] or form}: {reply.status_code}: {reply.text[:200]}")
    return reply


@contextmanager
def running(project: str, *options: str, **env):
    """Start one app, wait until it answers, and stop it at the end."""
    import httpx

    server = subprocess.Popen([sys.executable, "main.py", "--no-browser", *options], cwd=ROOT / project, env={**os.environ, **env})
    try:
        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError(f"{project} stopped while starting. Its error is printed above.")
            try:
                httpx.get(f"http://127.0.0.1:{PORTS[project]}/api/health", timeout=2).raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(1)
        else:
            raise RuntimeError(f"{project} did not answer within a minute")
        yield server
    finally:
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()


def miss(project: str, source: str, expected, got):
    """Write down a wrong answer, and print the first ones."""
    rows = misses.setdefault(project, [])
    rows.append({"input": source, "expected": expected, "got": got})
    if len(rows) <= MISSES_TO_PRINT:
        print(f"  MISS {project} | input: {source} | expected: {expected} | got: {got}", flush=True)
    elif len(rows) == MISSES_TO_PRINT + 1:
        print("  more misses are saved in misses.json", flush=True)


def progress(project: str, what: str, number: int, total: int, started: float, every: int = 50):
    if number % every == 0 or number == total:
        print(f"  {project}: {what}: {number} of {total}, {time.time() - started:.0f} s", flush=True)


def share(part: int, whole: int) -> dict:
    return {"right": part, "of": whole, "percent": round(100 * part / whole, 1) if whole else None}


def sample_folder(project: str) -> Path:
    folder = ROOT / project / "samples"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("sample-*"):
        old.unlink()
    return folder


def median_seconds(calls: list) -> float:
    """The middle time of these calls. The first call is not counted, because it loads the model."""
    times = []
    for call in calls:
        clock = time.time()
        call()
        times.append(time.time() - clock)
    return round(statistics.median(times[1:]), 2)


# ---------- One check per project ----------

def check_background_removal():
    import numpy as np
    from PIL import Image

    project = "background-removal"
    folder = sample_folder(project)
    for number, data in enumerate(public_data.load_free_photos().values(), 1):
        Image.open(io.BytesIO(data)).convert("RGB").save(folder / f"sample-{number}.jpg", quality=92)
    pets = downloads[project].result()
    rows = {}
    for model, minutes in (("quick", 3), ("best", 3)):       # at least 30 photos, and more if there is time
        with running(project) as server:
            if model == "best":
                take_screenshot(project, [("check", "input[value=best]"), ("click", "#samples button")])
            values, times, started = {}, [], time.time()
            for number, pet in enumerate(pets, 1):
                clock = time.time()
                reply = ask_app(project, "remove", {"file": (pet["name"], pet["photo"])}, accept=(200, 422), model=model)
                times.append(time.time() - clock)
                marks = np.asarray(Image.open(io.BytesIO(pet["marks"])))
                # 422 means that the app found no clear object. That is a wrong answer, not a crash.
                kept = np.asarray(Image.open(io.BytesIO(reply.content)))[..., 3] >= 128 if reply.status_code == 200 else np.zeros_like(marks, dtype=bool)
                known, animal = marks != 3, marks == 1
                value = float((animal & kept & known).sum() / max(1, ((animal | kept) & known).sum()))
                values[pet["name"]] = round(value, 3)
                if value < 0.5:
                    miss(project, f"{pet['name']} with {model}", "the animal, IoU 0.5 or more", f"IoU {value:.2f}")
                progress(project, model, number, len(pets), started)
                if number >= 30 and time.time() - started > minutes * 60:
                    print(f"  {project}: {model}: stopped after {number} photos, time limit", flush=True)
                    break
            memory = re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{server.pid}/status").read_text()) if Path("/proc").exists() else None
        rows[model] = {
            "photos": len(values), "middle_iou": round(statistics.median(values.values()), 3), "mean_iou": round(statistics.mean(values.values()), 3),
            "above_0.9": share(sum(value > 0.9 for value in values.values()), len(values)), "below_0.5": share(sum(value < 0.5 for value in values.values()), len(values)),
            "cpu_seconds": round(statistics.median(times[1:]), 2), "highest_memory_mb": round(int(memory[1]) / 1024) if memory else None, "values": values,
        }
    both = list(rows["best"]["values"])          # the photos that both models did, for a fair comparison
    rows["same_photos"] = {"photos": len(both), **{f"{model}_middle_iou": round(statistics.median(rows[model]["values"][name] for name in both if name in rows[model]["values"]), 3) for model in ("quick", "best")}}
    results[project] = rows


def check_small_objects():
    project = "small-objects"
    scores = load_script("tracker-comparison", "scores")     # its box functions are tested, so they are used here too
    photos = downloads[project].result()
    folder = sample_folder(project)
    from PIL import Image

    for number, photo in enumerate(sorted(photos, key=lambda photo: -len(photo["boxes"]))[:2], 1):
        Image.open(io.BytesIO(photo["photo"])).convert("RGB").save(folder / f"sample-{number}.jpg", quality=80)
    groups = {"car": "cars", "bus": "buses and trucks", "truck": "buses and trucks", "motorcycle": "motorcycles"}
    rows, started = {}, time.time()
    with running(project):
        take_screenshot(project, [("click", "#samples button")])
        for tile in (0, 2048, 1024):
            name = f"tiles of {tile}" if tile else "as one picture"
            found, labelled, right, boxes, seconds, lengths = {}, {}, 0, 0, [], []
            for number, photo in enumerate(photos, 1):
                reply = ask_app(project, "search", {"file": (photo["name"], photo["photo"])}, tile=tile).json()
                upright = [[min(x for x, _ in item["corners"]), min(y for _, y in item["corners"]), max(x for x, _ in item["corners"]), max(y for _, y in item["corners"])] for item in reply["vehicles"]]
                pairs = scores.pair_up(scores.overlaps([box for _, box in photo["boxes"]], upright), {})
                missing = []
                for i, (kind, _) in enumerate(photo["boxes"]):
                    group = groups[kind]
                    labelled[group] = labelled.get(group, 0) + 1
                    found[group] = found.get(group, 0) + (i in pairs)
                    if i not in pairs:
                        missing.append(kind)
                right += len(pairs)
                boxes += len(upright)
                seconds.append(reply["seconds"])
                lengths.append(reply["length_for_model"] or 0)
                if tile == 1024 and (missing or len(upright) > len(pairs)):
                    miss(project, photo["name"], f"{len(photo['boxes'])} vehicles", f"{len(pairs)} found, missing: {', '.join(sorted(set(missing))) or 'none'}, false: {len(upright) - len(pairs)}")
                progress(project, name, number, len(photos), started, every=20)
            rows[name] = {
                "found": {group: share(found[group], labelled[group]) for group in labelled}, "all_found": share(sum(found.values()), sum(labelled.values())),
                "right_answers": share(right, boxes), "gpu_seconds": round(statistics.median(seconds[1:]), 2), "middle_length_for_model": round(statistics.median(lengths), 1),
            }
    with running(project, CUDA_VISIBLE_DEVICES=""):
        for tile, name in ((0, "as one picture"), (2048, "tiles of 2048"), (1024, "tiles of 1024")):
            rows[name]["cpu_seconds"] = median_seconds([lambda photo=photo: ask_app(project, "search", {"file": (photo["name"], photo["photo"])}, tile=tile) for photo in photos[:4]])
    results[project] = {"photos": len(photos), **rows}


def changed_copy(data: bytes, change: int) -> bytes:
    """A copy as people make them: smaller, low quality, cut at the sides, or brighter."""
    from PIL import Image, ImageEnhance

    image, quality = Image.open(io.BytesIO(data)).convert("RGB"), 90
    if change == 0:
        image = image.resize((image.width // 2, image.height // 2))
    elif change == 1:
        quality = 25
    elif change == 2:
        image = image.crop((image.width // 20, image.height // 20, image.width - image.width // 20, image.height - image.height // 20))
    else:
        image = ImageEnhance.Brightness(image).enhance(1.3)
    file = io.BytesIO()
    image.save(file, "JPEG", quality=quality)
    return file.getvalue()


def check_similar_images():
    import httpx

    project, changes = "similar-images", ("half size", "low quality", "cut at the sides", "brighter")
    kinds = downloads[project].result()
    folder, number = sample_folder(project), 0
    for kind in ("butterfly", "chair", "dolphin", "elephant", "ferry", "flamingo", "helicopter", "laptop", "lotus", "pizza", "sunflower", "umbrella"):
        for name, data in public_data.spread(kinds[kind], 3):
            number += 1
            (folder / f"sample-{number:02}-{kind}.jpg").write_bytes(data)
    first = next(folder.glob("sample-01-*.jpg"))
    (folder / f"sample-{number + 1}-small-copy.jpg").write_bytes(changed_copy(first.read_bytes(), 0))

    library = [(f"{kind}__{name}", data) for kind, photos in kinds.items() for name, data in photos[:10]]
    questions = [(f"{kind}__{name}", data) for kind, photos in kinds.items() for name, data in photos[10:12]]
    kind_of = lambda name: name.split("__")[0]
    temporary = public_data.DATA / "library.db"
    for old in public_data.DATA.glob("*.db"):
        old.unlink()
    with running(project, "--library", str(public_data.DATA / "screenshot.db")):
        take_screenshot(project, [("click", "#add-samples"), ("wait",), ("fill", "#text", "a yellow flower"), ("click", "#words button")])
    counts = {"photo": [0, 0, 0], "words": [0, 0, 0]}            # first right, right in the first five, questions
    with running(project, "--library", str(temporary)):
        started = time.time()
        for number, (name, data) in enumerate(library, 1):
            ask_app(project, "photos", {"file": (name, data)})
            progress(project, "photos added", number, len(library), started, every=200)

        def judge(way, question, kind, photos):
            right = [kind_of(photo["name"]) == kind for photo in photos]
            counts[way][0] += right[0]
            counts[way][1] += sum(right)
            counts[way][2] += 1
            if not right[0]:
                miss(project, f"{way}: {question}", kind, f"{kind_of(photos[0]['name'])} ({photos[0]['score']})")

        for name, data in questions:
            judge("photo", name, kind_of(name), ask_app(project, "search", {"file": (name, data)}, count=5).json()["photos"])
        for kind in kinds:
            text = f"a photo of a {kind.replace('_', ' ')}"
            judge("words", text, kind, ask_app(project, "search", text=text, count=5).json()["photos"])

        copies = {change: [0, 0, 0] for change in changes}       # original comes first, above the limit, copies
        for number, (name, data) in enumerate(public_data.spread(library, 100)):
            change = changes[number % 4]
            best = ask_app(project, "search", {"file": ("copy.jpg", changed_copy(data, number % 4))}, count=1).json()["photos"][0]
            copies[change][0] += best["name"] == name
            copies[change][1] += best["name"] == name and best["score"] >= 0.95
            copies[change][2] += 1
            if best["name"] != name or best["score"] < 0.95:
                miss(project, f"copy ({change}) of {name}", "the original, 0.95 or more", f"{best['name']}, {best['score']}")
        groups = httpx.get(f"http://127.0.0.1:{PORTS[project]}/api/doubles", timeout=600).json()["groups"]
        for group in groups:
            print("  doubles in the library:", ", ".join(photo["name"] for photo in group), flush=True)
    with running(project, "--library", str(public_data.DATA / "cpu.db"), CUDA_VISIBLE_DEVICES=""):
        seconds = median_seconds([lambda name=name, data=data: ask_app(project, "photos", {"file": (name, data)}) for name, data in library[:11]])
    results[project] = {
        "photos_in_library": len(library), "kinds": len(kinds),
        **{f"search_with_{way}": {"questions": total, "first_photo_right": share(first_right, total), "right_in_first_five": share(five, 5 * total)} for way, (first_right, five, total) in counts.items()},
        "copies": {change: {"original_first": share(a, total), "above_limit": share(b, total)} for change, (a, b, total) in copies.items()},
        "all_copies": {"original_first": share(sum(row[0] for row in copies.values()), 100), "above_limit": share(sum(row[1] for row in copies.values()), 100)},
        "photos_called_doubles_in_the_library": sum(map(len, groups)), "cpu_seconds_to_add_a_photo": seconds,
    }


def as_photo(photo) -> bytes:
    """The app takes JPG, PNG, WebP and BMP. A few test photos have another format inside, so they are saved as JPEG."""
    from PIL import Image

    data = photo.read()
    if data.startswith((b"\xff\xd8", b"\x89PNG")):
        return data
    file = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(file, "JPEG", quality=95)
    return file.getvalue()


def check_plant_disease():
    project = "plant-disease"
    lab, field = downloads[project].result()
    leaves = load_script(project, "leaves")
    rows, started = {}, time.time()
    with running(project):
        take_screenshot(project, [("click", "#samples button")])
        for name, photos in (("lab", public_data.spread(lab, 400)), ("field", field)):
            right = answered = right_answered = plant_right = 0
            for number, photo in enumerate(photos, 1):
                reply = ask_app(project, "check", {"file": ("leaf.jpg", as_photo(photo))}).json()
                expected, best = leaves.describe(photo.label), reply["guesses"][0]
                good = (best["plant"], best["condition"]) == (expected["plant"], expected["condition"])
                right += good
                plant_right += best["plant"] == expected["plant"]
                answered += reply["sure"]
                right_answered += reply["sure"] and good
                if reply["sure"] and not good:
                    miss(project, photo.name, f"{expected['plant']}: {expected['condition']}", f"{best['plant']}: {best['condition']} ({best['score']})")
                progress(project, f"{name} photos", number, len(photos), started, every=100)
            rows[name] = {"photos": len(photos), "right": share(right, len(photos)), "plant_right": share(plant_right, len(photos)), "got_an_answer": share(answered, len(photos)), "right_when_answered": share(right_answered, answered)}
    with running(project, CUDA_VISIBLE_DEVICES=""):
        rows["cpu_seconds"] = median_seconds([lambda photo=photo: ask_app(project, "check", {"file": ("leaf.jpg", as_photo(photo))}) for photo in field[:11]])
    results[project] = {**rows, "training": json.loads((ROOT / project / "weights/results.json").read_text(encoding="utf-8"))}


def check_tracker_comparison():
    """Both cameras show a window of the same size. In one case the window stays in the middle, in the other it moves."""
    import cv2

    project, window = "tracker-comparison", (1440, 810)
    videos = downloads[project].result()
    scores, video, trackers, camera = (load_script(project, "scores"), *(importlib.import_module(name) for name in ("video", "trackers", "moving_camera")))
    folder = sample_folder(project)

    def place(moving: bool, seconds: float, frame) -> tuple[int, int]:
        room = frame.shape[1] - window[0], frame.shape[0] - window[1]
        return camera.window_place(seconds, *room) if moving else (room[0] // 2, room[1] // 2)

    def cut(frame, corner):
        return frame[corner[1]:corner[1] + window[1], corner[0]:corner[0] + window[0]].copy()

    # The two samples: 8 seconds of the same video, at two thirds of the size.
    source = next(item for item in videos if item["name"] == "3_pigeons_3")
    info, truth, small = video.video_info(source["path"], longest=600), scores.read_truth(source["truth"]), (960, 540)
    for number, moving in enumerate((False, True), 1):
        writer = cv2.VideoWriter(str(folder / f"sample-{number}.webm"), cv2.VideoWriter_fourcc(*"VP80"), info["fps"], small)
        labels = {}
        for index, (frame_number, frame) in enumerate(video.read_frames(source["path"], info["step"], round(8 * info["fps"]))):
            corner = place(moving, index / info["fps"], frame)
            writer.write(cv2.resize(cut(frame, corner), small, interpolation=cv2.INTER_AREA))
            seen = camera.move_boxes(truth.get(frame_number, []), corner, *window)
            labels[index + 1] = [(thing, [value * small[0] / window[0] for value in box]) for thing, box in seen]
        writer.release()
        (folder / f"sample-{number}.txt").write_text(scores.write_truth(labels), encoding="utf-8")

    rows, seconds, frames, started = {}, dict.fromkeys(trackers.NAMES, 0.0), 0, time.time()
    for number, item in enumerate(videos, 1):
        info, truth = video.video_info(item["path"], longest=600), scores.read_truth(item["truth"])
        followers = {moving: trackers.Follower("birds") for moving in (False, True)}
        tracks = {(moving, name): {} for moving in followers for name in trackers.NAMES}
        seen = {moving: {} for moving in followers}
        for index, (frame_number, frame) in enumerate(video.read_frames(item["path"], info["step"], round(5 * info["fps"]))):
            if frame_number > max(truth):        # the labels can stop before the video
                break
            for moving, follower in followers.items():
                corner = place(moving, index / info["fps"], frame)
                for name, found in follower.next(cut(frame, corner)).items():
                    tracks[moving, name][frame_number] = found
                seen[moving][frame_number] = camera.move_boxes(truth.get(frame_number, []), corner, *window)
        for (moving, name), found in tracks.items():
            row = scores.score(seen[moving], found, sorted(seen[moving]))
            rows.setdefault((moving, name), []).append(row)
            seconds[name] += followers[moving].seconds[name]
            frames += name == "bytetrack" and len(seen[moving])
            if row["switches"]:
                miss(project, f"{item['name']}, {'moving' if moving else 'fixed'} camera, {trackers.NAMES[name]}", f"{row['objects']} birds, 0 number changes", f"{row['switches']} number changes, IDF1 {row['idf1']}")
        progress(project, "videos, each with two cameras", number, len(videos), started, every=5)
    with running(project):
        take_screenshot(project, [("click", "#samples button:nth-of-type(2)")])
    with running(project, CUDA_VISIBLE_DEVICES=""):
        sample = {"file": ("sample.webm", (folder / "sample-2.webm").read_bytes()), "truth": ("sample.txt", (folder / "sample-2.txt").read_bytes())}
        reply = ask_app(project, "compare", sample, kind="birds").json()
    results[project] = {
        "videos": len(videos), "frames_with_each_camera": frames // 2,
        **{f"{'moving' if moving else 'fixed'} camera, {trackers.NAMES[name]}": scores.add_up(found) for (moving, name), found in rows.items()},
        "milliseconds_per_frame": {trackers.NAMES[name]: round(1000 * value / frames, 1) for name, value in seconds.items()},
        "cpu_seconds_per_video_second": round(reply["seconds"] / reply["video_seconds"], 1), "sample_2": reply["trackers"],
    }


# ---------- Screenshots ----------

def take_screenshot(project: str, actions: list[tuple]):
    """Use the page like a visitor and save a picture for a wide screen and for a phone."""
    if arguments.skip_screenshots:
        return
    from playwright.sync_api import sync_playwright

    folder = ROOT / project / "screenshots"
    folder.mkdir(exist_ok=True)

    def wait_until_done(page):
        page.wait_for_function("(() => { const box = document.getElementById('status'); return /^(Done|Found|No)/.test(box.textContent) || box.classList.contains('error'); })()", timeout=300000)
        page.wait_for_timeout(1000)              # let the page finish drawing

    try:
        with sync_playwright() as player:
            browser = player.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 860}, color_scheme="light")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{PORTS[project]}")
            page.wait_for_load_state("networkidle")
            for action, *values in actions:
                if action == "click":
                    page.click(*values)
                elif action == "check":
                    page.check(*values)
                elif action == "fill":
                    page.fill(*values)
                elif action == "wait":
                    wait_until_done(page)
            wait_until_done(page)
            status, failed = page.inner_text("#status"), page.eval_on_selector("#status", "(box) => box.classList.contains('error')")
            page.screenshot(path=folder / "page.png", full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(500)
            fits = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.screenshot(path=folder / "phone.png", full_page=True)
            browser.close()
        results[f"{project}: page"] = {"status": status, "script_errors": errors, "fits_phone": fits}
        if failed or errors or not fits:
            problems.append(f"{project}: page: {results[f'{project}: page']}")
    except Exception as error:
        problems.append(f"{project}: page: {type(error).__name__}: {str(error)[:300]}")


# ---------- Run everything ----------

CHECKS = {
    "similar-images": check_similar_images, "small-objects": check_small_objects, "plant-disease": check_plant_disease,
    "tracker-comparison": check_tracker_comparison, "background-removal": check_background_removal,
}
downloads = {}


def load_leaves() -> tuple[list, list]:
    """The test photos of plant-disease, exactly the ones that train.py kept away from the training."""
    data = load_script("plant-disease", "training_data")
    return data.load_lab()[1], data.load_field()[1]


def machine() -> dict:
    import torch
    import ultralytics

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {"gpu": gpu, "cpu_cores": os.cpu_count(), "python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__}


def run_tests(name: str, projects: list[str], **env):
    """Run the tests, keep the full output in a file and print the end of it."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "run_tests.py"), *projects], env={**os.environ, **env},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    (OUTPUT / f"{name}.txt").write_text(done.stdout, encoding="utf-8")
    print(done.stdout[-5000:], flush=True)
    counts, project = {}, ""
    for line in done.stdout.splitlines():
        if line.startswith("=== "):      # run_tests.py prints the project name like this
            project = line.strip("= ")
        elif re.match(r"\d+ (passed|failed|skipped|error)", line):
            counts[project] = line
    results[name] = {"result": "passed" if done.returncode == 0 else "FAILED", "projects": counts}
    if done.returncode:
        problems.append(f"{name}: a test failed, see kaggle_output/{name}.txt")


def without_details(value):
    """The long lists are only in the JSON file, not on the screen."""
    if isinstance(value, dict):
        return {key: without_details(part) for key, part in value.items() if key not in ("values", "classes", "training")}
    return value


def save_results(started: float):
    results["problems"] = problems
    results["total_minutes"] = round((time.time() - started) / 60, 1)
    (OUTPUT / "kaggle_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUTPUT / "misses.json").write_text(json.dumps(misses, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    started = time.time()
    chosen = arguments.only or list(CHECKS)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not arguments.skip_install:
        shell(f'"{sys.executable}" -m pip install -q -r "{ROOT / "requirements.txt"}" "pytest>=8" "httpx>=0.27" playwright')
        if not arguments.skip_screenshots:
            try:
                shell(f'"{sys.executable}" -m playwright install --with-deps chromium')
            except subprocess.CalledProcessError as error:
                problems.append(f"Chromium could not be installed, so there are no screenshots: {error}")
                arguments.skip_screenshots = True
    given = next(arguments.weights.rglob("plant-disease/weights"), None) if arguments.weights else None
    if given:                            # put the weights and the samples next to main.py
        shutil.copytree(given.parent, ROOT / "plant-disease", dirs_exist_ok=True)
    ready = list(chosen)
    if "plant-disease" in chosen:
        weights = ROOT / "plant-disease/weights"
        if not (weights / "best.pt").exists():
            ready.remove("plant-disease")
            problems.append("plant-disease: the trained weights are missing. Run kaggle/train_on_kaggle.py first.")
        elif json.loads((weights / "results.json").read_text(encoding="utf-8")).get("trial"):
            print("plant-disease: these weights come from a short trial training. Do not publish their numbers.", flush=True)

    loaders = {
        "background-removal": public_data.load_pets, "small-objects": public_data.load_drone, "similar-images": public_data.load_caltech,
        "plant-disease": load_leaves, "tracker-comparison": public_data.load_pigeons,
    }
    with ThreadPoolExecutor(5) as pool:
        downloads.update({project: pool.submit(loaders[project]) for project in ready})      # they run while the tests run
        print("\n##### 1. Light tests, no model", flush=True)
        run_tests("light_tests", chosen, RUN_MODEL_TESTS="0")
        results["machine"] = machine()

        print("##### 2. Real data through each app", flush=True)
        for project in ready:
            clock = time.time()
            if clock - started > LAST_START_MINUTES * 60:
                problems.append(f"{project}: not run, time limit. Run it alone with --skip-install --only {project}")
                continue
            print(f"{project}: started, minute {(clock - started) / 60:.1f}", flush=True)
            try:
                CHECKS[project]()
                print(f"  {project}: {json.dumps(without_details(results[project]), ensure_ascii=False)}", flush=True)
            except Exception as error:
                traceback.print_exc()
                problems.append(f"{project}: {type(error).__name__}: {error}")
            print(f"{project}: finished after {time.time() - clock:.0f} s, {len(misses.get(project, []))} misses", flush=True)
            save_results(started)        # after every project, so a stopped run still leaves its numbers

    if ready:
        print("\n##### 3. Tests with the real models", flush=True)       # last, because the samples are made in step 2
        run_tests("model_tests", ready, RUN_MODEL_TESTS="1", PYTEST_ADDOPTS="-m model")
    for project in ready:
        for part in ("samples", "screenshots"):
            if (ROOT / project / part).exists():
                shutil.copytree(ROOT / project / part, OUTPUT / "repository" / project / part, dirs_exist_ok=True)
    save_results(started)

    print("\n##### 4. Results")
    for name, value in results.items():
        print(f"{name}: {json.dumps(without_details(value), ensure_ascii=False)}")
    folder = Path("/kaggle/working") if Path("/kaggle/working").exists() else ROOT
    print("Saved:", shutil.make_archive(str(folder / "image_understanding_output"), "zip", OUTPUT))
    for problem in problems:
        print("PROBLEM:", problem)
    print("FINISHED WITH ERRORS" if problems else "ALL DONE")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", choices=list(CHECKS), help="check only this project")
    parser.add_argument("--weights", type=Path, help="folder of an unpacked trained-weights.zip")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-screenshots", action="store_true")
    arguments = parser.parse_args()
    main()
