# Sketch → Photo Face Retrieval

Cross-domain face retrieval: given an artist's sketch, rank the matching subject photos in a
1,046-identity gallery. One encoder embeds sketches and photos into a shared 512-d space and
matches are ranked by cosine similarity — the RAG pattern (embed → vector search → rank),
with images instead of text.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face_Spaces-FFD21E?logo=huggingface&logoColor=black)](https://neuronsbyisshu-sketch-photo-retrieval.hf.space)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-serve-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-13%20passed-brightgreen)](#run-locally)
[![Data licence](https://img.shields.io/badge/data-FS2K%20research--only-lightgrey)](#licence--data)

**Live demo:** [neuronsbyisshu-sketch-photo-retrieval.hf.space](https://neuronsbyisshu-sketch-photo-retrieval.hf.space)
· [Space page](https://huggingface.co/spaces/neuronsbyisshu/sketch-photo-retrieval)
· [Source](https://github.com/Aditya-k63/sketch-photo-retrieval)

## Results — FS2K test split, gallery = 1,046 identities

| Metric | Baseline (frozen VGGFace2) | Fine-tuned (ArcFace + cross-modal align) |
|---|---|---|
| sketch → photo Rank-1 | 16.73% [14.5–19.1] | **57.74% [54.9–60.9]** |
| sketch → photo Rank-5 | 37.95% | **82.22%** |
| sketch → photo MRR | 0.273 | **0.685** |
| photo → sketch Rank-1 | 20.27% | 56.41% |
| Random chance Rank-1 | 0.096% | 0.096% |

Per-style sketch → photo Rank-1 (vs the full 1,046-photo gallery):

| Sketch style | n (test) | Baseline | Fine-tuned |
|---|---|---|---|
| 0 | 619 | 11.79% | **53.96%** |
| 1 | 381 | 22.83% | **62.73%** |
| 2 | 46 | 32.61% | **67.39%** |

- **Dataset:** [FS2K](https://github.com/DengPingFan/FS2K) — 2,104 photo–sketch pairs
  (1,058 train / 1,046 test), identity-disjoint splits (0 identity overlap), research use only.
- **Model:** InceptionResnetV1 (VGGFace2 pretrained), 160×160 inputs. Fine-tuned for 30 epochs
  with ArcFace (margin 0.5, scale 32) + cross-modal cosine alignment loss (weight 1.0);
  checkpoint chosen on a 159-identity validation split at epoch 9 (val Rank-1 88.68%).
- **CIs:** 95% percentile bootstrap over the 1,046 test queries. Training and evaluation ran
  on a Kaggle T4 GPU (notebook stored on Kaggle).

## Try it live

Open the [web demo](https://neuronsbyisshu-sketch-photo-retrieval.hf.space), upload a sketch in
the *Search* tab, and get the top-5 matched identities with cosine similarity scores. The
*Model & metrics* tab shows the evaluation numbers.

The public Space is a **licence-safe deployment (Option A)**: it ships the fine-tuned model,
precomputed test embeddings and metrics, and returns matched identities and similarities only.
FS2K gallery photos are **not** redistributed, so results show placeholders instead of photos.

**Python client** (`pip install gradio_client`):

```python
from gradio_client import Client, handle_file

client = Client("neuronsbyisshu/sketch-photo-retrieval")
cards_html, table_md = client.predict(
    handle_file("sketch.jpg"), 5, api_name="/search"
)
print(table_md)
```

The Gradio endpoint also serves the two-step HTTP API at
`https://neuronsbyisshu-sketch-photo-retrieval.hf.space/gradio_api/call/search`. Run the
FastAPI app locally with your own FS2K copy to see the matched photos.

## How it works

```
photo / sketch (any size, RGB)
      │
      ▼
preprocess: RGB → Resize(160×160) → ToTensor → Normalize(0.5, 0.5)
      │
      ▼
InceptionResnetV1 backbone (fine-tuned) → L2-normalised 512-d embedding
      │
      ▼
cosine search over 1,046 gallery photo embeddings   (numpy in-memory | pgvector HNSW)
      │
      ▼
top-5 identities with similarity scores  ──►  /search API + web UI
```

- **Shared encoder** fine-tuned end-to-end with an ArcFace head and a cross-modal cosine
  alignment loss that pulls each sketch toward its paired photo embedding.
- **Exact training-identical preprocessing** at inference: RGB → Resize 160×160 →
  ToTensor → Normalize(0.5, 0.5).
- **Two interchangeable vector backends**: in-memory numpy matrix (demo / CPU) or
  Postgres + pgvector with an HNSW `vector_cosine_ops` index (Docker).
- **FastAPI serving**: `/search`, `/photo/{path}`, `/health`, `/metrics`, and `/` UI.

## Run locally

Download the three artifacts from the Kaggle notebook **Output** panel into `artifacts/`:

| File | Size | Purpose |
|---|---|---|
| `best_arcface.pt` | ~114 MB | fine-tuned backbone + ArcFace head (serving loads `backbone.*`) |
| `test_embeddings_finetuned.npz` | ~4 MB | 1,046 gallery embeddings + sketch embeddings + labels |
| `metrics.json` | < 1 KB | evaluation numbers (served at `/metrics`) |

Set `FS2K_ROOT` (default `D:\FS2K`) so the API can serve matched gallery photos.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -e ".[dev,serve]"
pytest -q

$env:VECTOR_BACKEND = "memory"
uvicorn sketch2photo.serving.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`, upload a sketch and see the top-5 photos. Photo serving
auto-enables when `FS2K_ROOT` exists; force it with `SERVE_PHOTOS=1` or turn it off with
`SERVE_PHOTOS=0` (the UI then shows identity + similarity cards). Smoke-test:

```powershell
curl.exe -s -X POST "http://127.0.0.1:8000/search?top_k=5" `
  -F "file=@D:\FS2K\sketch\sketch1\sketch0110.jpg"
```

## Run with Docker + pgvector

```powershell
docker compose up --build
```

- `db` = `pgvector/pgvector:pg16`; the API seeds it from
  `artifacts/test_embeddings_finetuned.npz` on first start and creates an HNSW index with
  `vector_cosine_ops`
- `api` serves on `http://localhost:8000` with `VECTOR_BACKEND=pgvector`
- `artifacts/` and FS2K (`${FS2K_ROOT:-D:/FS2K}`) are mounted read-only at runtime, never
  baked into the image — the published image stays small and contains no research data

Published image (`sketch-photo-retrieval` on Docker Hub):

```powershell
docker run --rm -p 8000:8000 `
  -e VECTOR_BACKEND=pgvector `
  -e DATABASE_URL=postgresql://sketch2photo:sketch2photo@host.docker.internal:5433/sketch2photo `
  -e FS2K_ROOT=/data/FS2K `
  -v ${PWD}/artifacts:/app/artifacts:ro `
  -v D:/FS2K:/data/FS2K:ro `
  <dockerhub-user>/sketch-photo-retrieval:latest
```

`.github/workflows/docker-publish.yml` runs tests on every push/PR and, on `main` or a `v*`
tag, builds `docker/Dockerfile` and pushes to Docker Hub. Add two repository secrets
(Settings → Secrets and variables → Actions): `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`
(access token with Read & Write).

## Deploy your own Space

The public demo is a **Gradio Space on ZeroGPU** (free accounts can host up to two; Docker
Spaces require PRO). Inference runs on **CPU** inside the Space, so it never consumes
ZeroGPU quota.

```powershell
pip install -e ".[dev,serve,deploy]"
.\.venv\Scripts\hf.exe auth login   # paste a Write token from huggingface.co/settings/tokens
python scripts\deploy_hf_space.py   # creates/updates <user>/sketch-photo-retrieval
```

`deploy_hf_space.py` validates the local artifacts, assembles `build/hf-space/` (README with
`sdk: gradio`, `app.py`, `requirements.txt`, `src/`, `artifacts/`), creates the Space on
`zero-a10g` hardware, uploads the folder (weights via HF LFS) and prints the app URL.
Use `--staging-only` to just inspect the folder; `--repo-id` / `--private` override the
target. Re-run after any change to publish an update.

ZeroGPU build notes:

- `requirements.txt` pins `torch==2.13.0` + `torchvision==0.28.0` (matching the ZeroGPU
  image). `facenet-pytorch==2.6.0` cannot be listed there because its metadata pins
  `torch<2.3.0`, so `app.py` installs it at startup with `pip install --no-deps --target <tmp>`.
- ZeroGPU requires at least one `@spaces.GPU` function bound to a Gradio event; `app.py`
  binds a hidden, never-clicked stub button, so no GPU is ever allocated.

## Repository layout

```
sketch-photo-retrieval/
├── src/sketch2photo/
│   ├── paths.py              single source of truth for all paths
│   ├── serving/
│   │   ├── encoder.py        loads best_arcface.pt, training-identical preprocessing
│   │   ├── store.py          InMemoryPhotoIndex + PgVectorPhotoStore (HNSW)
│   │   ├── app.py            FastAPI: /search, /photo, /health, /metrics, / (UI)
│   │   └── ui.py             upload page (single HTML string)
│   ├── data/                 data layer (Kaggle notebook phase)
│   ├── models/               model definitions (Kaggle notebook phase)
│   └── eval/                 retrieval metrics (Kaggle notebook phase)
├── scripts/
│   ├── seed_pgvector.py      manual pgvector seeding
│   └── deploy_hf_space.py    publish the demo to Hugging Face Spaces
├── deploy/hf-space/          Gradio app + Space README (front-matter) + requirements
├── docker/Dockerfile         CPU inference image
├── docker-compose.yml        api + pgvector Postgres
├── artifacts/                best_arcface.pt, embeddings npz, metrics.json (gitignored)
├── data/                     FS2K dataset (gitignored; see data/README.md)
└── tests/                    path, store, preprocessing-parity, deploy tests
```

## Licence & data

The [FS2K](https://github.com/DengPingFan/FS2K) dataset is **research-only** and is not
redistributed in this repository or on the public Space. `data/` and `artifacts/` are
gitignored; only source, docs, tests, Docker and CI files live on GitHub. To run locally,
obtain FS2K from its official source and place your own trained artifacts in `artifacts/`.

## Roadmap

- [x] Phase 0 — environment & repo scaffold
- [x] Phase 1 — EDA, pairing, identity-disjoint splits (Kaggle notebook)
- [x] Phase 2 — baseline: frozen VGGFace2 encoder → embeddings → Rank-1 / Rank-5
- [x] Phase 3 — domain adaptation: ArcFace + cross-modal alignment fine-tune
- [x] Phase 4 — evaluation: bootstrap CIs, per-style slices, error analysis, t-SNE
- [x] Phase 5 — deployment: FastAPI + pgvector + Docker demo, Hugging Face Gradio Space (ZeroGPU free tier, artifacts only)
- [x] Phase 6 — resume write-up & interview prep
