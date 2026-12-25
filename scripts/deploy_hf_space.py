"""Publish the public demo (Option A) to Hugging Face Spaces (Gradio SDK).

Why Gradio: Hugging Face now requires a PRO subscription to create Docker or
Gradio Spaces on free CPU hardware, but free accounts in good standing can host
up to two Gradio Spaces on ZeroGPU. This app runs inference on CPU there, so it
does not use the ZeroGPU quota.

What gets uploaded to the Space repo (separate from the GitHub repo):
    README.md         <- deploy/hf-space/README.md (HF front-matter, sdk: gradio)
    app.py            <- deploy/hf-space/app.py (Gradio UI + API endpoint /search)
    requirements.txt  <- deploy/hf-space/requirements.txt (zerogpu-compatible torch pin;
                         facenet-pytorch is installed --no-deps at startup in app.py
                         because its metadata pins torch<2.3.0)
    src/              <- package source (no __pycache__)
    artifacts/        <- best_arcface.pt, test_embeddings_finetuned.npz, metrics.json

Only precomputed embeddings + model weights are uploaded. Raw FS2K images are
never uploaded (research-only licence).

Usage (after `hf auth login` or with HF_TOKEN set):
    python scripts/deploy_hf_space.py
    python scripts/deploy_hf_space.py --staging-only
    python scripts/deploy_hf_space.py --repo-id <user>/sketch-photo-retrieval
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = ROOT / "deploy" / "hf-space"
STAGING_DIR = ROOT / "build" / "hf-space"
SPACE_HARDWARE = "zero-a10g"  # free-tier-eligible Gradio hardware; app uses CPU
ARTIFACTS = (
    "best_arcface.pt",
    "test_embeddings_finetuned.npz",
    "metrics.json",
)
# Guard against Git LFS pointer files or truncated copies (size in MB).
MIN_SIZE_MB = {
    "best_arcface.pt": 50.0,
    "test_embeddings_finetuned.npz": 1.0,
}
DEPLOY_FILES = ("README.md", "app.py", "requirements.txt")


def validate_artifacts(artifacts_dir: Path = ROOT / "artifacts") -> None:
    missing = [name for name in ARTIFACTS if not (artifacts_dir / name).is_file()]
    if missing:
        raise SystemExit(f"Missing artifact(s) in {artifacts_dir}: {', '.join(missing)}")
    for name, min_mb in MIN_SIZE_MB.items():
        size_mb = (artifacts_dir / name).stat().st_size / 1e6
        if size_mb < min_mb:
            raise SystemExit(
                f"artifacts/{name} looks truncated ({size_mb:.1f} MB < {min_mb} MB)"
            )


def build_staging(
    staging_dir: Path = STAGING_DIR,
    artifacts_dir: Path = ROOT / "artifacts",
) -> Path:
    """Assemble the exact folder that is uploaded to the Space repo."""
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    for name in DEPLOY_FILES:
        shutil.copy2(DEPLOY_DIR / name, staging_dir / name)
    shutil.copytree(
        ROOT / "src",
        staging_dir / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )

    (staging_dir / "artifacts").mkdir()
    for name in ARTIFACTS:
        shutil.copy2(artifacts_dir / name, staging_dir / "artifacts" / name)
    return staging_dir


def app_url(repo_id: str) -> str:
    """Direct app URL for a Space (HF flattens owner/repo into a subdomain)."""
    subdomain = repo_id.replace("/", "-").replace("_", "-").lower()
    return f"https://{subdomain}.hf.space"


def resolve_repo_id(api, repo_id: str | None) -> str:
    if repo_id:
        return repo_id
    username = api.whoami()["name"]
    return f"{username}/sketch-photo-retrieval"


def upload_space(repo_id: str, staging_dir: Path, private: bool) -> None:
    try:
        from huggingface_hub import HfApi
    except ModuleNotFoundError as exc:
        raise SystemExit(
            'huggingface_hub is not installed. Run: pip install "huggingface_hub>=0.25"'
        ) from exc

    api = HfApi()
    repo_id = resolve_repo_id(api, repo_id)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware=SPACE_HARDWARE,
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(staging_dir),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy Gradio sketch-to-photo retrieval demo (artifacts only, no FS2K photos)",
    )
    print(f"space: https://huggingface.co/spaces/{repo_id}")
    print(f"app:   {app_url(repo_id)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default=None,
        help="HF repo id (default: <whoami>/sketch-photo-retrieval)",
    )
    parser.add_argument("--private", action="store_true", help="Create a private Space")
    parser.add_argument(
        "--staging-only",
        action="store_true",
        help="Build build/hf-space and list files without uploading",
    )
    parser.add_argument("--staging-dir", type=Path, default=STAGING_DIR)
    args = parser.parse_args()

    validate_artifacts()
    staging = build_staging(args.staging_dir)
    files = sorted(
        p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()
    )
    print(f"staging: {staging} ({len(files)} files)")
    if args.staging_only:
        for name in files:
            print(f"  {name}")
        return

    upload_space(args.repo_id, staging, args.private)


if __name__ == "__main__":
    main()
