"""Take a photo of a leaf and see which disease it may have. The model was trained for this job."""
import argparse
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import model
from leaves import make_answer, plants
from uploads import open_photo, read_upload

HERE = Path(__file__).parent

app = FastAPI(title="Plant disease check")


@app.post("/api/check")
async def check_api(file: UploadFile = File(...)):
    image = open_photo(await read_upload(file))
    # The model is slow, so run it in a worker thread and keep the page responsive.
    scores = await run_in_threadpool(model.score_leaf, image)
    return make_answer(scores, model.training_results().get("limit", 0.5))


@app.get("/api/info")
def info():
    """What the page needs at the start: samples, known plants and the test numbers."""
    results = model.training_results()
    return {
        "ready": model.WEIGHTS.exists(), "limit": results.get("limit", 0.5), "test": results.get("test"), "plants": plants(),
        "samples": sorted(path.name for path in (HERE / "samples").glob("*.jpg")),
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


(HERE / "samples").mkdir(exist_ok=True)      # empty until train.py has put the samples here
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8704)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
