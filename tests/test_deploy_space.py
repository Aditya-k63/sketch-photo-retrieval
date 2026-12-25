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


def test_space_readme_frontmatter_targets_gradio_python312() -> None:
    text = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    frontmatter = yaml.safe_load(text.split("---", 2)[1])
    assert frontmatter["sdk"] == "gradio"
    assert frontmatter["app_file"] == "app.py"
    assert str(frontmatter["python_version"]) == "3.12"
    assert "sdk_version" in frontmatter


def test_space_requirements_pin_zerogpu_torch_without_facenet_or_gradio() -> None:
    text = (SPACE_DIR / "requirements.txt").read_text(encoding="utf-8")
    requirement_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    # facenet-pytorch 2.6.0 pins torch<2.3.0 and breaks the ZeroGPU build; app.py
    # installs it with `pip install --no-deps` instead.
    assert not any(line.lower().startswith("facenet") for line in requirement_lines)
    assert not any(line.lower().startswith("gradio") for line in requirement_lines)
    zero_gpu_torch = {"2.13.0", "2.12.1", "2.11.0", "2.10.0", "2.9.1", "2.8.0"}
    torch_lines = [line for line in requirement_lines if line.startswith("torch==")]
    assert len(torch_lines) == 1
    assert torch_lines[0].removeprefix("torch==") in zero_gpu_torch
    assert any(line.startswith("torchvision==") for line in requirement_lines)
    assert not any("+cpu" in line for line in requirement_lines)
    assert "download.pytorch.org/whl/cpu" not in text


def test_space_app_exposes_search_api_and_keeps_photos_off() -> None:
    app_source = (SPACE_DIR / "app.py").read_text(encoding="utf-8")
    assert 'api_name="search"' in app_source
    assert 'SERVE_PHOTOS", "0"' in app_source
    assert "def search(" in app_source
    # facenet-pytorch must be installed out-of-band (--no-deps) for torch 2.13.
    assert "facenet-pytorch=={FACENET_VERSION}" in app_source
    assert '"--no-deps"' in app_source
    assert "_ensure_facenet_pytorch()" in app_source
    # ZeroGPU requires at least one @spaces.GPU function bound to a Gradio event;
    # it is a hidden, never-clicked stub so CPU inference never uses GPU quota.
    assert "import spaces" in app_source
    assert "@spaces.GPU" in app_source
    assert "stub_btn.click(" in app_source
    compile(app_source, "deploy/hf-space/app.py", "exec")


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
        "app.py",
        "requirements.txt",
        "src/sketch2photo/serving/app.py",
        "src/sketch2photo/serving/encoder.py",
        "src/sketch2photo/serving/store.py",
        "artifacts/best_arcface.pt",
        "artifacts/test_embeddings_finetuned.npz",
        "artifacts/metrics.json",
    ):
        assert required in files
    assert not any(name.lower().endswith((".jpg", ".jpeg", ".png")) for name in files)
    assert not any("__pycache__" in name for name in files)
