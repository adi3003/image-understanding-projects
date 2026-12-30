"""Remove the background of a photo on your own computer, and put in a colour, a blur or nothing at all."""
import argparse
import hashlib
import io
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from cutout import put_on, read_background
from model import MODEL_DIR, MODELS, find_object
from uploads import open_photo, read_upload

HERE = Path(__file__).parent
MAX_SIDE = 2500                      # larger photos are made smaller first, to save time and memory

app = FastAPI(title="Background removal")
last = {}                            # the mask of the last photo


def remove_background(data: bytes, name: str, background: str | tuple) -> tuple[bytes, float]:
    """All steps. Returns the PNG file and the share of the photo that was kept."""
    image = open_photo(data)
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    # Changing only the background must be fast, so the mask of the last photo is kept.
    key = (hashlib.sha256(data).hexdigest(), name)
    mask = last.get(key)
    if mask is None:
        mask = find_object(image, name)
        last.clear()
        last[key] = mask
    if mask.max() < 0.5:
        raise HTTPException(422, "I found no clear object in this photo. Try one where the main thing stands out.")
    file = io.BytesIO()
    put_on(image, mask, background).save(file, "PNG")
    return file.getvalue(), float(mask.mean())


@app.post("/api/remove")
async def remove_api(file: UploadFile = File(...), model: str = Form("quick"), background: str = Form("transparent")):
    data = await read_upload(file)
    if model not in MODELS:
        raise HTTPException(400, "Choose the model quick or best.")
    try:
        new_background = read_background(background)
    except ValueError as error:
        raise HTTPException(400, str(error))
    # The model is slow, so run it in a worker thread and keep the page responsive.
    picture, kept = await run_in_threadpool(remove_background, data, model, new_background)
    return Response(picture, media_type="image/png", headers={"X-Kept": f"{kept:.3f}"})


@app.get("/api/info")
def info():
    """What the page needs at the start: the samples, and which models are already on this computer."""
    return {
        "samples": sorted(path.name for path in (HERE / "samples").glob("*.jpg")),
        "downloaded": [name for name, model in MODELS.items() if (MODEL_DIR / model["file"]).exists()],
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


(HERE / "samples").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8701)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
