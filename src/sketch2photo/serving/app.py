"""FastAPI service: POST /search (sketch image) -> top-k matching photos.

Environment variables:
    VECTOR_BACKEND  "memory" (default, local demo) or "pgvector" (Postgres + pgvector)
    DATABASE_URL    pgvector DSN, e.g. postgresql://sketch2photo:sketch2photo@db:5432/sketch2photo
    FS2K_ROOT       extracted FS2K folder used to serve the matched gallery photos
                    (default: D:\\FS2K)
    SERVE_PHOTOS    "1" to serve FS2K gallery photos, "0" to disable. Default: auto
                    (enabled only when FS2K_ROOT exists). The public Hugging Face
                    Space disables it because FS2K images are research-only.
"""

from __future__ import annotations

import io
import json
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from sketch2photo import paths
from sketch2photo.serving.encoder import SketchEncoder
from sketch2photo.serving.store import (
    InMemoryPhotoIndex,
    PgVectorPhotoStore,
    ensure_pgvector_seeded,
)
from sketch2photo.serving.ui import INDEX_HTML

EMBEDDINGS_NPZ = paths.ARTIFACTS_DIR / "test_embeddings_finetuned.npz"
METRICS_JSON = paths.ARTIFACTS_DIR / "metrics.json"
DEFAULT_DSN = "postgresql://sketch2photo:sketch2photo@db:5432/sketch2photo"


class SearchResult(BaseModel):
    rank: int
    identity: str
    similarity: float
    style: int | None = None
    photo_url: str | None = None


class SearchResponse(BaseModel):
    backend: str
    top_k: int
    results: list[SearchResult]


@lru_cache(maxsize=1)
def get_encoder() -> SketchEncoder:
    return SketchEncoder()


@lru_cache(maxsize=1)
def get_store():
    backend = os.environ.get("VECTOR_BACKEND", "memory").lower()
    if backend == "memory":
        return "memory", InMemoryPhotoIndex.from_npz(EMBEDDINGS_NPZ)
    if backend == "pgvector":
        dsn = os.environ.get("DATABASE_URL", DEFAULT_DSN)
        ensure_pgvector_seeded(dsn, EMBEDDINGS_NPZ)
        return "pgvector", PgVectorPhotoStore(dsn)
    raise ValueError(f"Unknown VECTOR_BACKEND={backend!r}")


def photos_available() -> bool:
    """Whether matched gallery photos can be served from FS2K_ROOT.

    FS2K images are research-only and are NOT redistributed with the public
    Hugging Face Space, so photo serving auto-disables when FS2K_ROOT is
    missing. Override explicitly with SERVE_PHOTOS=1 or SERVE_PHOTOS=0.
    """
    override = os.environ.get("SERVE_PHOTOS")
    if override is not None:
        return override.strip().lower() in {"1", "true", "yes", "on"}
    return Path(os.environ.get("FS2K_ROOT", r"D:\FS2K")).is_dir()


def photo_file(identity: str) -> Path | None:
    """Map an annotation identity like 'photo1/image0110' to a file in FS2K."""
    root = Path(os.environ.get("FS2K_ROOT", r"D:\FS2K"))
    subset, stem = identity.split("/")
    folder = root / "photo" / subset
    if not folder.is_dir():
        return None
    for ext in (".jpg", ".jpeg", ".png", ".JPG"):
        candidate = folder / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    matches = [p for p in folder.iterdir() if p.stem.lower() == stem.lower()]
    return matches[0] if matches else None


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Warm up on startup so the first /search isn't slow.
    get_encoder()
    get_store()
    yield


app = FastAPI(
    title="Sketch -> Photo Face Retrieval",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.get("/health")
def health() -> dict:
    backend, store = get_store()
    gallery = len(store.embeddings) if backend == "memory" else "pgvector"
    return {
        "status": "ok",
        "backend": backend,
        "gallery_size": gallery,
        "device": str(get_encoder().device),
        "photos": photos_available(),
    }


@app.get("/metrics")
def metrics() -> dict:
    if not METRICS_JSON.is_file():
        raise HTTPException(status_code=404, detail="metrics.json not found in artifacts/")
    return json.loads(METRICS_JSON.read_text(encoding="utf-8"))


@app.post("/search", response_model=SearchResponse)
async def search(
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=20),
) -> SearchResponse:
    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail="Uploaded file is not a readable image"
        ) from exc

    backend, store = get_store()
    query_embedding = get_encoder().embed_image(image)
    hits = store.search(query_embedding, top_k=top_k)
    show_photos = photos_available()
    results = [
        SearchResult(
            rank=i + 1,
            identity=hit.identity,
            similarity=hit.similarity,
            style=hit.style,
            photo_url=f"/photo/{hit.identity}" if show_photos else None,
        )
        for i, hit in enumerate(hits)
    ]
    return SearchResponse(backend=backend, top_k=top_k, results=results)


@app.get("/photo/{identity:path}")
def photo(identity: str) -> FileResponse:
    if not photos_available():
        raise HTTPException(
            status_code=404,
            detail="Photo serving is disabled on this deployment "
            "(FS2K images are not redistributed).",
        )
    path = photo_file(identity)
    if path is None:
        raise HTTPException(
            status_code=404, detail="Photo not found (check FS2K_ROOT)"
        )
    return FileResponse(path)
