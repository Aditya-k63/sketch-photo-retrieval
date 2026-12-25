"""Single source of truth for project paths.

Every module imports paths from here instead of building them ad hoc, so the
layout is changed in exactly one place.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
CHECKPOINTS_DIR: Path = ARTIFACTS_DIR / "checkpoints"
EMBEDDINGS_DIR: Path = ARTIFACTS_DIR / "embeddings"

CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"
