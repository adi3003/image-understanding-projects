"""Read uploaded photos, and refuse files that are empty, too large or not a photo."""
import io

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps

MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000              # stops a small file that opens into a huge image


async def read_upload(file: UploadFile) -> bytes:
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data


def open_photo(data: bytes) -> Image.Image:
    """Open a photo and turn it the right way up."""
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "BMP"])
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "The image is too large. Use one below 40 megapixels.")
        # Phones store rotation as a note in the file. Apply it, so everything matches what people see.
        return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, "This is not an image I can read. Use JPG, PNG, WebP or BMP.")
