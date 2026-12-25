"""Checks for the Hugging Face Space deployment bundle (Option A: no FS2K photos)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from sketch2photo import paths

ROOT = paths.PROJECT_ROOT
SPACE_DIR = ROOT / "deploy" / "hf-space"
ARTIFACTS = ("best_arcface.pt", "test_embeddings_finetuned.npz", "metrics.json")


def _deploy_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "deploy_hf_space", ROOT / "scripts" / "deploy_hf_space.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_space_app_url() -> None:
    module = _deploy_module()
    assert (
        module.app_url("Aditya-k63/sketch-photo-retrieval")
        == "https://aditya-k63-sketch-photo-retrieval.hf.space"
    )


def test_space_readme_frontmatter_targets_docker_port_8000() -> None:
    text = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    frontmatter = yaml.safe_load(text.split("---", 2)[1])
    assert frontmatter["sdk"] == "docker"
    assert frontmatter["app_port"] == 8000


def test_space_dockerfile_bakes_artifacts_and_disables_photos() -> None:
    dockerfile = (SPACE_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "SERVE_PHOTOS=0" in dockerfile
    assert "COPY artifacts ./artifacts" in dockerfile
    assert "EXPOSE 8000" in dockerfile
    assert "VECTOR_BACKEND=memory" in dockerfile


@pytest.mark.skipif(
    not all((ROOT / "artifacts" / name).is_file() for name in ARTIFACTS),
    reason="artifacts not available locally",
)
def test_staging_contains_app_and_artifacts_but_no_images(tmp_path: Path) -> None:
    module = _deploy_module()
    module.validate_artifacts()
    staging = module.build_staging(tmp_path / "space")
    files = {p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()}

    for required in (
        "README.md",
        "Dockerfile",
        "pyproject.toml",
        "src/sketch2photo/serving/app.py",
        "artifacts/best_arcface.pt",
        "artifacts/test_embeddings_finetuned.npz",
        "artifacts/metrics.json",
    ):
        assert required in files
    assert not any(name.lower().endswith((".jpg", ".jpeg", ".png")) for name in files)
    assert not any("__pycache__" in name for name in files)
