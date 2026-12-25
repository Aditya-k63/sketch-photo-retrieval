"""Serving parity checks.

The saved test embeddings were computed in the Kaggle notebook with the exact
same preprocessing the serving encoder must reproduce. If preprocessing ever
drifts (resize, normalization, RGB conversion, wrong checkpoint), these tests
catch it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sketch2photo import paths

CKPT = paths.ARTIFACTS_DIR / "best_arcface.pt"
NPZ = paths.ARTIFACTS_DIR / "test_embeddings_finetuned.npz"
FS2K_ROOT = Path(os.environ.get("FS2K_ROOT", r"D:\FS2K"))


def _sketch_path(identity: str) -> Path:
    subset, stem = identity.split("/")
    num = int("".join(ch for ch in stem if ch.isdigit()))
    folder = FS2K_ROOT / "sketch" / f"sketch{subset[-1]}"
    for ext in (".jpg", ".png", ".JPG"):
        candidate = folder / f"sketch{num:04d}{ext}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Sketch for {identity} not found under {folder}")


requires_artifacts = pytest.mark.skipif(
    not (CKPT.is_file() and NPZ.is_file()),
    reason="model artifacts not downloaded into artifacts/",
)


@requires_artifacts
def test_encoder_reproduces_saved_sketch_embedding() -> None:
    from sketch2photo.serving.encoder import SketchEncoder

    data = np.load(NPZ, allow_pickle=True)
    identity = str(data["identities"][0])
    sketch = _sketch_path(identity)
    if not sketch.is_file():
        pytest.skip("FS2K dataset not available locally")

    encoder = SketchEncoder(device="cpu")
    with Image.open(sketch) as im:
        emb = encoder.embed_image(im)

    cosine = float(emb @ data["sketch_embs"][0])
    assert cosine > 0.999, f"serving embedding differs from training embedding: {cosine}"


@requires_artifacts
def test_saved_embeddings_reproduce_reported_metrics() -> None:
    """Guards npz integrity: query order, gallery order and label alignment.

    If the saved arrays were misaligned, brute-force search over them would not
    reproduce the Rank-1 score reported in metrics.json.
    """
    import json

    data = np.load(NPZ, allow_pickle=True)
    ids = data["identities"].astype(str)
    sims = data["sketch_embs"] @ data["photo_embs"].T
    rank1 = float((ids[sims.argmax(axis=1)] == ids).mean())

    reported = json.loads((paths.ARTIFACTS_DIR / "metrics.json").read_text())["finetuned_sketch_to_photo"]["Rank-1"]
    assert rank1 == pytest.approx(reported, abs=1e-6)


@requires_artifacts
def test_index_agrees_with_saved_embeddings_for_a_hit() -> None:
    from sketch2photo.serving.store import InMemoryPhotoIndex

    data = np.load(NPZ, allow_pickle=True)
    ids = data["identities"].astype(str)
    index = InMemoryPhotoIndex.from_npz(NPZ)

    # Pick a query that the saved embeddings retrieve correctly (Rank-1 is ~58%,
    # so query 0 is not guaranteed to be a hit — it is actually a miss).
    sims = data["sketch_embs"] @ data["photo_embs"].T
    hit_idx = int(np.flatnonzero(ids[sims.argmax(axis=1)] == ids)[0])

    hits = index.search(data["sketch_embs"][hit_idx], top_k=1)
    assert hits[0].identity == ids[hit_idx]


def test_photos_available_env_override(monkeypatch, tmp_path) -> None:
    from sketch2photo.serving import app as app_module

    monkeypatch.setenv("FS2K_ROOT", str(tmp_path / "missing"))
    monkeypatch.delenv("SERVE_PHOTOS", raising=False)
    assert app_module.photos_available() is False

    monkeypatch.setenv("FS2K_ROOT", str(tmp_path))
    assert app_module.photos_available() is True

    monkeypatch.setenv("SERVE_PHOTOS", "0")
    assert app_module.photos_available() is False

    monkeypatch.setenv("SERVE_PHOTOS", "1")
    assert app_module.photos_available() is True

