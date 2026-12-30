"""Search your own photos with words or with another photo, and find photos that you have twice."""
import argparse
import hashlib
import io
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from library import Library
from model import embed
from uploads import open_photo, read_upload

HERE = Path(__file__).parent
SMALL_SIDE = 480                     # the library keeps a small copy of each photo, not the photo itself

app = FastAPI(title="Similar images")
library = Library()                  # in memory, until main() opens the real file


def add_photo(name: str, data: bytes) -> bool:
    """Add one photo to the library. Returns False when exactly this file is already there."""
    digest = hashlib.sha256(data).hexdigest()
    if library.has(digest):
        return False
    image = open_photo(data)
    vector = embed(image)
    image.thumbnail((SMALL_SIDE, SMALL_SIDE))
    file = io.BytesIO()
    image.save(file, "JPEG", quality=85)
    library.add(digest, name, file.getvalue(), vector)
    return True


@app.post("/api/photos")
async def add_api(file: UploadFile = File(...)):
    data = await read_upload(file)
    # The model is slow, so run it in a worker thread and keep the page responsive.
    new = await run_in_threadpool(add_photo, Path(file.filename or "photo").name, data)
    return {"new": new, "count": len(library.ids)}


@app.get("/api/photos")
def list_api(count: int = Query(60, ge=1, le=500)):
    return {"count": len(library.ids), "photos": library.newest(count)}


@app.get("/api/photos/{photo_id}/picture")
def picture_api(photo_id: int):
    picture = library.picture(photo_id)
    if picture is None:
        raise HTTPException(404, "This photo is not in the library.")
    return Response(picture, media_type="image/jpeg")


@app.delete("/api/photos/{photo_id}")
def remove_api(photo_id: int):
    library.remove(photo_id)
    return {"count": len(library.ids)}


@app.delete("/api/photos")
def clear_api():
    library.remove()
    return {"count": 0}


@app.post("/api/search")
async def search_api(text: str = Form("", max_length=300), file: UploadFile | None = File(None), count: int = Form(12, ge=1, le=100)):
    """Search with a text or with a photo. The searched photo is not added to the library."""
    if not library.ids:
        raise HTTPException(400, "The library is empty. Add some photos first.")
    if file is not None:
        vector = await run_in_threadpool(embed, open_photo(await read_upload(file)))
    elif text.strip():
        vector = await run_in_threadpool(embed, None, text.strip())
    else:
        raise HTTPException(400, "Write what you are looking for, or choose a photo.")
    return {"photos": library.search(vector, count)}


@app.get("/api/doubles")
def doubles_api(limit: float = Query(0.95, ge=0.5, le=1)):
    return {"groups": library.doubles(limit)}


@app.get("/api/info")
def info():
    return {"samples": sorted(path.name for path in (HERE / "samples").glob("*.jpg"))}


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
    parser.add_argument("--port", type=int, default=8703)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--library", type=Path, default=HERE / "library.db", help="the file that keeps the library")
    args = parser.parse_args()
    library.open(args.library)
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
