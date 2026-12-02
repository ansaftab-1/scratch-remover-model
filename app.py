from contextlib import asynccontextmanager
import os
from urllib.parse import quote
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from engine import CPU_THREADS, PhotoRestorationEngine, REPO_DIR

engine: PhotoRestorationEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    if os.path.isdir(REPO_DIR):
        engine = PhotoRestorationEngine(REPO_DIR)
    yield
    engine = None


app = FastAPI(title="BOPBTL Photo Restoration API", lifespan=lifespan)


@app.get("/")
def health_check():
    return {
        "status": "running",
        "model": "Bringing Old Photos Back to Life",
        "engine_loaded": engine is not None,
        "cpu_threads": CPU_THREADS,
        "cuda_available": torch.cuda.is_available(),
    }


@app.post("/restore")
def restore_photo(
    file: UploadFile = File(...),
    with_scratch: bool = Form(True),
):
    global engine
    if engine is None:
        if not os.path.isdir(REPO_DIR):
            raise HTTPException(
                status_code=500,
                detail="BOPBTL repository directory not found. Run setup first.",
            )
        engine = PhotoRestorationEngine(REPO_DIR)

    image_bytes = file.file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        restored_png = engine.restore_bytes(image_bytes, with_scratch=with_scratch)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Restoration failed: {exc}")

    base_stem = os.path.splitext(file.filename or "output")[0]
    out_name = f"restored_{base_stem}.png"
    ascii_name = out_name.encode("ascii", "ignore").decode("ascii") or "restored_output.png"
    disposition = f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(out_name)}"

    return Response(
        content=restored_png,
        media_type="image/png",
        headers={"Content-Disposition": disposition},
    )
