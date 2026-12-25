"""Gradio app for the public Hugging Face Space (Option A: no FS2K photos).

Runs the fine-tuned sketch encoder on CPU (~0.2-0.5 s per query, no GPU quota
used) and searches the precomputed 1,046-photo test embeddings. FS2K images are
research-only and are not redistributed, so results show identity + cosine
similarity only.

Deployed as a Gradio Space on ZeroGPU hardware (HF's free tier for personal
accounts in good standing). The callable API endpoint is ``/search``:

    from gradio_client import Client, handle_file
    client = Client("neuronsbyisshu/sketch-photo-retrieval")
    cards_html, table_md = client.predict(handle_file("sketch.jpg"), 5, api_name="/search")
"""

from __future__ import annotations

import html
import importlib
import json
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("VECTOR_BACKEND", "memory")
os.environ.setdefault("SERVE_PHOTOS", "0")

import spaces
import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

from sketch2photo.serving.encoder import SketchEncoder  # noqa: E402
from sketch2photo.serving.store import InMemoryPhotoIndex  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
EMBEDDINGS_NPZ = ARTIFACTS / "test_embeddings_finetuned.npz"
METRICS_JSON = ARTIFACTS / "metrics.json"

HEADER_HTML = """
<style>
.s2p-note { background:#eff6ff; border:1px solid #bfdbfe; color:#1e40af; border-radius:8px;
  padding:10px 14px; font-size:.88rem; margin:10px 0 16px; }
.s2p-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(170px, 1fr));
  gap:14px; margin-top:8px; }
.s2p-card { border:1px solid #e5e7eb; border-radius:10px; overflow:hidden; background:#fff; }
.s2p-card.s2p-hit { border-color:#16a34a; box-shadow:0 0 0 2px #bbf7d0; }
.s2p-ph { aspect-ratio:1/1; display:flex; flex-direction:column; align-items:center;
  justify-content:center; gap:6px; padding:10px; text-align:center; color:#64748b;
  background:linear-gradient(135deg,#e2e8f0,#f8fafc); }
.s2p-ph svg { width:44px; height:44px; opacity:.55; }
.s2p-ph span { font-size:.72rem; word-break:break-all; line-height:1.25; }
.s2p-meta { padding:10px; font-size:.85rem; }
.s2p-rank { font-weight:700; color:#2563eb; }
.s2p-badges { margin-top:6px; display:flex; flex-wrap:wrap; gap:4px; }
.s2p-badges span { padding:2px 8px; border-radius:999px; background:#f1f5f9; font-size:.75rem; }
.s2p-empty { color:#64748b; font-size:.9rem; padding:18px 0; }
</style>
<div>
  <h2 style="margin-bottom:2px;">Sketch → Photo Face Retrieval</h2>
  <div style="color:#64748b; font-size:.92rem;">
    Upload an artist's sketch · the fine-tuned encoder embeds it · cosine search ranks the
    1,046-photo gallery · results show matched identity + similarity
  </div>
  <div class="s2p-note">
    Gallery photos are not included in this public deployment (FS2K images are research-only),
    so matches show the identity and cosine similarity only.
  </div>
</div>
"""

PERSON_SVG = (
    '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
    '<path d="M12 12a5 5 0 1 0 0-10 5 5 0 0 0 0 10Zm0 2c-4.4 0-8 2.2-8 5v1h16v-1c0-2.8-3.6-5-8-5Z"/>'
    "</svg>"
)


FACENET_VERSION = "2.6.0"


@spaces.GPU
def _gpu_startup_stub() -> None:
    """Never called.

    ZeroGPU refuses to start a Space (``No @spaces.GPU function detected``)
    unless at least one decorated function is registered. Search itself runs
    on CPU, so this stub is wired to a hidden, never-clicked button and never
    consumes GPU quota.
    """
    return None


def _ensure_facenet_pytorch() -> None:
    """Make ``facenet_pytorch`` importable without touching torch 2.13.

    facenet-pytorch 2.6.0 metadata pins torch<2.3.0, so pip cannot install it
    alongside ZeroGPU's torch 2.13.0. Install the pure-Python wheel with
    ``--no-deps`` into a writable temp dir and put that dir on sys.path.
    """
    try:
        importlib.import_module("facenet_pytorch")
        return
    except ImportError:
        pass
    target = Path(tempfile.gettempdir()) / f"s2p_facenet_pytorch_{FACENET_VERSION}"
    if not (target / "facenet_pytorch").is_dir():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--no-cache-dir",
                "--no-deps",
                "--target",
                str(target),
                f"facenet-pytorch=={FACENET_VERSION}",
            ],
            check=True,
        )
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))


@lru_cache(maxsize=1)
def _encoder() -> SketchEncoder:
    _ensure_facenet_pytorch()
    return SketchEncoder(device="cpu")


@lru_cache(maxsize=1)
def _index() -> InMemoryPhotoIndex:
    return InMemoryPhotoIndex.from_npz(EMBEDDINGS_NPZ)


def _to_pil(image: object) -> Image.Image:
    """Accept whatever Gradio hands us (PIL, numpy array, or {'path': ...})."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, dict) and image.get("path"):
        with Image.open(image["path"]) as im:
            return im.convert("RGB")
    return Image.fromarray(image).convert("RGB")  # type: ignore[arg-type]


def _cards_html(hits) -> str:
    parts = ['<div class="s2p-grid">']
    for i, hit in enumerate(hits, start=1):
        ident = html.escape(str(hit.identity))
        style = "?" if hit.style is None else str(hit.style)
        first = " s2p-hit" if i == 1 else ""
        parts.append(
            f'<div class="s2p-card{first}">'
            f'<div class="s2p-ph">{PERSON_SVG}<span>{ident}</span></div>'
            '<div class="s2p-meta">'
            f'<div class="s2p-rank">#{i}</div>'
            f"<div>{ident}</div>"
            '<div class="s2p-badges">'
            f"<span>cosine {hit.similarity:.3f}</span>"
            f"<span>style {style}</span>"
            "</div></div></div>"
        )
    parts.append("</div>")
    return "".join(parts)


def _table_md(hits) -> str:
    rows = [
        "| Rank | Identity | Cosine similarity | Style |",
        "|---|---|---|---|",
    ]
    for i, hit in enumerate(hits, start=1):
        style = "?" if hit.style is None else str(hit.style)
        rows.append(f"| {i} | `{hit.identity}` | {hit.similarity:.4f} | {style} |")
    return "\n".join(rows)


def search(image: object, top_k: int) -> tuple[str, str]:
    """Embed an uploaded sketch and return (cards_html, table_markdown)."""
    if image is None:
        return '<div class="s2p-empty">Upload a sketch image first.</div>', ""
    try:
        pil = _to_pil(image)
    except Exception:
        return '<div class="s2p-empty">Could not read that image.</div>', ""

    emb = _encoder().embed_image(pil)
    hits = _index().search(emb, top_k=int(top_k))
    return _cards_html(hits), _table_md(hits)


def _metrics_markdown() -> str:
    if not METRICS_JSON.is_file():
        return "_metrics.json not found in artifacts._"
    data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    base = data.get("baseline_sketch_to_photo", {})
    ft = data.get("finetuned_sketch_to_photo", {})
    p2s = data.get("finetuned_photo_to_sketch", {})
    return "\n".join(
        [
            "## Evaluation — FS2K test split (gallery = 1,046 identities)",
            "",
            "| Metric | Baseline (frozen VGGFace2) | Fine-tuned (ArcFace + alignment) |",
            "|---|---|---|",
            f"| sketch → photo Rank-1 | {base.get('Rank-1', 0) * 100:.2f}% | "
            f"**{ft.get('Rank-1', 0) * 100:.2f}%** |",
            f"| sketch → photo Rank-5 | {base.get('Rank-5', 0) * 100:.2f}% | "
            f"**{ft.get('Rank-5', 0) * 100:.2f}%** |",
            f"| sketch → photo MRR | {base.get('MRR', 0):.3f} | **{ft.get('MRR', 0):.3f}** |",
            f"| photo → sketch Rank-1 | — | {p2s.get('Rank-1', 0) * 100:.2f}% |",
            f"| Random chance Rank-1 | {data.get('chance_rank1', 0) * 100:.3f}% | "
            f"{data.get('chance_rank1', 0) * 100:.3f}% |",
            "",
            "Model: InceptionResnetV1 (VGGFace2 pretrained), 160×160 inputs, 512-d L2-normalised "
            "embeddings. Fine-tuned with ArcFace + cross-modal cosine alignment; best checkpoint "
            f"chosen on a held-out validation split (epoch {data.get('best_epoch', '?')}, "
            f"val Rank-1 {data.get('best_val_rank1', 0) * 100:.2f}%).",
            "",
            "Source + deployment docs: <https://github.com/Aditya-k63/sketch-photo-retrieval>",
        ]
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Sketch → Photo Face Retrieval") as demo:
        gr.HTML(HEADER_HTML)
        # Satisfies ZeroGPU's startup scan; hidden and never clicked, so no GPU
        # allocation ever happens (all inference is CPU).
        stub_btn = gr.Button(visible=False)
        stub_btn.click(
            _gpu_startup_stub, inputs=None, outputs=None, api_name=False
        )
        with gr.Tabs():
            with gr.Tab("Search"):
                with gr.Row():
                    with gr.Column(scale=1):
                        query = gr.Image(type="pil", label="Query sketch")
                        top_k = gr.Slider(
                            minimum=1, maximum=10, value=5, step=1, label="Top-k"
                        )
                        run_btn = gr.Button("Find matches", variant="primary")
                    with gr.Column(scale=2):
                        cards = gr.HTML(
                            '<div class="s2p-empty">Upload a sketch and click '
                            "“Find matches”.</div>"
                        )
                        table = gr.Markdown()
                run_btn.click(
                    search,
                    inputs=[query, top_k],
                    outputs=[cards, table],
                    api_name="search",
                )
            with gr.Tab("Model & metrics"):
                gr.Markdown(_metrics_markdown())
        gr.Markdown(
            "Runs on CPU inside a free ZeroGPU Gradio Space (no GPU quota used). "
            "API: `gradio_client` → `Client('neuronsbyisshu/sketch-photo-retrieval')` "
            "→ `predict(image, 5, api_name='/search')`."
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    _encoder()
    _index()
    demo.launch()
