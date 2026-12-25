"""Seed pgvector from the embeddings produced by the Kaggle notebook.

The API also seeds automatically on startup in pgvector mode; this script is for
manual / scripted use:

    python scripts/seed_pgvector.py
"""

from __future__ import annotations

import os

from sketch2photo import paths
from sketch2photo.serving.store import ensure_pgvector_seeded

if __name__ == "__main__":
    dsn = os.environ.get(
        "DATABASE_URL",
        "postgresql://sketch2photo:sketch2photo@localhost:5433/sketch2photo",
    )
    npz = paths.ARTIFACTS_DIR / "test_embeddings_finetuned.npz"
    ensure_pgvector_seeded(dsn, npz)
    print(f"pgvector seeded from {npz}")
