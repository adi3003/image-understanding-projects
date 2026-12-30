"""Follow objects in a video with ByteTrack and with BoT-SORT, and see side by side which one keeps the numbers better."""
import argparse
import tempfile
import threading
import time
import uuid
import webbrowser
from contextlib import suppress
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import trackers
from scores import describe, read_truth, score
from uploads import read_upload
from video import MAX_SECONDS, SideBySide, looks_like_video, read_frames, video_info

HERE = Path(__file__).parent

app = FastAPI(title="ByteTrack or BoT-SORT")
results_dir = tempfile.TemporaryDirectory(prefix="tracker-comparison-", ignore_cleanup_errors=True)   # deleted when the app stops
busy = threading.Lock()              # one video at a time
progress = {"done": 0, "total": 0}


def compare(path: Path, kind: str, truth: dict | None, video_out: Path) -> dict:
    """Follow the objects with both trackers, save the marked video and count."""
    info = video_info(path)
    names = list(trackers.NAMES)
    progress.update(done=0, total=info["frames"])
    follower = trackers.Follower(kind)
    tracks, frames = {name: {} for name in names}, []
    output = SideBySide(video_out, list(trackers.NAMES.values()), info["width"], info["height"], info["fps"])
    try:
        for number, frame in read_frames(path, info["step"], limit=round((MAX_SECONDS + 0.5) * info["fps"])):
            answers = follower.next(frame)
            for name in names:
                tracks[name][number] = answers[name]
            output.add(frame, [answers[name] for name in names])
            frames.append(number)
            progress["done"] = len(frames)
    finally:
        output.close()
    return {
        "frames": len(frames), "video_seconds": round(len(frames) / info["fps"], 1),
        "trackers": [{
            "name": trackers.NAMES[name], **describe(tracks[name], info["fps"]),
            "milliseconds_per_frame": round(1000 * follower.seconds[name] / len(frames), 1),
            "score": score(truth, tracks[name], frames) if truth else None,
        } for name in names],
    }


@app.post("/api/compare")
async def compare_api(file: UploadFile = File(...), kind: str = Form("people"), truth: UploadFile | None = File(None)):
    data = await read_upload(file)
    if not looks_like_video(data):
        raise HTTPException(400, "This is not a video I can read. Use MP4, WebM, MOV or AVI.")
    if kind not in trackers.KINDS:
        raise HTTPException(400, f"Choose one of these: {', '.join(trackers.KINDS)}.")
    try:
        labels = read_truth((await read_upload(truth)).decode("utf-8", "replace")) if truth else None
    except ValueError as error:
        raise HTTPException(400, str(error))
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Another video is being processed. Please wait for it to finish.")
    folder, name = Path(results_dir.name), uuid.uuid4().hex
    source, started = folder / f"{name}.mp4", time.perf_counter()
    try:
        source.write_bytes(data)
        # The work is slow, so run it in a worker thread. The page can still ask for progress.
        result = await run_in_threadpool(compare, source, kind, labels, folder / f"{name}.webm")
    finally:
        busy.release()
        with suppress(OSError):      # Windows can still hold the file; it goes away when the app stops
            source.unlink()
    return {**result, "video_url": f"/results/{name}.webm", "seconds": round(time.perf_counter() - started, 1)}


@app.get("/api/progress")
def show_progress():
    return progress


@app.get("/api/info")
def info():
    """The sample videos. Each one has a label file with the same name."""
    return {"kinds": list(trackers.KINDS), "samples": sorted(path.stem for path in (HERE / "samples").glob("*.webm"))}


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


(HERE / "samples").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")
app.mount("/results", StaticFiles(directory=results_dir.name), name="results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8705)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
