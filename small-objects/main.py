"""Find small vehicles in a large photo from above: cut the photo into tiles, search each tile, and join the answers."""
import argparse
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from model import MODEL_SIZE, VEHICLES, find_vehicles
from tiles import is_cut, join, make_tiles, model_view
from uploads import open_photo, read_upload

HERE = Path(__file__).parent
TILE_SIZES = (512, 1024, 2048)

app = FastAPI(title="Small objects in big photos")


def search(image: Image.Image, tile: int, confidence: float) -> dict:
    """Search the photo tile by tile, or as one picture when tile is 0."""
    clock = time.perf_counter()
    tiles = make_tiles(image.width, image.height, tile) if tile else [(0, 0, image.width, image.height)]
    found = []
    for area in tiles:
        for item in find_vehicles(image.crop(area), confidence):
            corners = [[round(x + area[0], 1), round(y + area[1], 1)] for x, y in item["corners"]]      # back to the whole photo
            found.append({**item, "corners": corners, "cut": is_cut(corners, area, image.width, image.height)})
    vehicles = join(found)
    longest = min(tile, max(image.size)) if tile else max(image.size)
    return {
        "tiles": len(tiles), "vehicles": [{key: item[key] for key in ("label", "score", "corners")} for item in vehicles],
        "counts": {label: sum(item["label"] == label for item in vehicles) for label in VEHICLES.values()},
        "doubles_removed": len(found) - len(vehicles), "seconds": round(time.perf_counter() - clock, 2),
        "length_for_model": model_view(vehicles, MODEL_SIZE / longest),
    }


@app.post("/api/search")
async def search_api(file: UploadFile = File(...), tile: int = Form(1024), confidence: float = Form(0.25, ge=0.05, le=0.95)):
    """Search a photo. tile=0 means: no tiles, the whole photo at once."""
    image = open_photo(await read_upload(file))
    if tile and tile not in TILE_SIZES:
        raise HTTPException(400, f"The tile size must be 0, {', '.join(map(str, TILE_SIZES))}.")
    # The model is slow, so run it in a worker thread and keep the page responsive.
    result = await run_in_threadpool(search, image, tile, confidence)
    return {"width": image.width, "height": image.height, **result}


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
    parser.add_argument("--port", type=int, default=8702)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
