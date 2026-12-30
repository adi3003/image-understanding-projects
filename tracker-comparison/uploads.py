"""Read uploaded files, and refuse empty and very large ones."""
from fastapi import HTTPException, UploadFile

MAX_BYTES = 15 * 1024 * 1024


async def read_upload(file: UploadFile) -> bytes:
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data
