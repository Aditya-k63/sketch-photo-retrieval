# Sketch → Photo Face Retrieval

Cross-domain face retrieval: given an artist's sketch, find the matching subject photo in a
gallery. One encoder embeds sketches and photos into a shared 512-d space; matches are ranked by
cosine similarity — the RAG pattern (embed → vector search → rank), with images instead of text.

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

Protocol:
- Dataset: [FS2K](https://github.com/DengPingFan/FS2K) — 2,104 photo–sketch pairs (1,058 train /
  1,046 test), identity-disjoint splits (0 identity overlap), research use only.
- Model: InceptionResnetV1 (VGGFace2 pretrained), 160×160 inputs. Fine-tuned for 30 epochs with
  ArcFace (margin 0.5, scale 32) + cross-modal cosine alignment loss (weight 1.0); checkpoint
  selected on a 159-identity validation split carved out of train at epoch 9 (val Rank-1 88.68%).
- 95% CIs by percentile bootstrap over the 1,046 test queries.
- Training and evaluation notebook ran on a Kaggle T4 GPU (the notebook itself is stored on Kaggle).

## Pipeline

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

## Artifacts required for serving

Download these three files from the Kaggle notebook **Output** panel into `artifacts/`:

| File | Size | Purpose |
|---|---|---|
| `best_arcface.pt` | ~114 MB | fine-tuned backbone + ArcFace head (serving loads `backbone.*`) |
| `test_embeddings_finetuned.npz` | ~4 MB | 1,046 gallery photo embeddings + sketch embeddings + labels |
| `metrics.json` | < 1 KB | evaluation numbers (served at `/metrics`) |

Also set `FS2K_ROOT` (default `D:\FS2K`) so the API can serve the matched gallery photos.

## Run locally (in-memory backend, no Docker needed)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -e ".[dev,serve]"
pytest -q

$env:VECTOR_BACKEND = "memory"
uvicorn sketch2photo.serving.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`, upload a sketch, and see the top-5 photos.
Photo serving auto-enables when `FS2K_ROOT` exists; force it with `SERVE_PHOTOS=1` or
turn it off with `SERVE_PHOTOS=0` (the UI then shows identity + similarity cards).
Smoke-test from PowerShell:

```powershell
curl.exe -s -X POST "http://127.0.0.1:8000/search?top_k=5" -F "file=@D:\FS2K\sketch\sketch1\sketch0110.jpg"
```

## Public demo — Hugging Face Spaces (Gradio + ZeroGPU)

Live app: **https://neuronsbyisshu-sketch-photo-retrieval.hf.space** (Space repo:
`neuronsbyisshu/sketch-photo-retrieval`).

The Space is a **public, licence-safe deployment (Option A)**: it serves the fine-tuned
model + precomputed test embeddings + metrics, and returns matched identities and cosine
similarities only. FS2K gallery photos are **not** redistributed, so results show no
thumbnail.

Why Gradio: Hugging Face now requires a PRO subscription to create Docker Spaces (and
Gradio Spaces on free CPU Basic); free personal accounts in good standing can still host
up to two Gradio Spaces on ZeroGPU. The app runs inference on CPU inside that Space, so
it never consumes ZeroGPU quota.

One-time / repeat deploy (Hugging Face account + `hf auth login`, or `HF_TOKEN`):

```powershell
pip install -e ".[dev,serve,deploy]"
.\.venv\Scripts\hf.exe auth login   # paste a Write token from huggingface.co/settings/tokens
python scripts\deploy_hf_space.py   # creates/updates <user>/sketch-photo-retrieval
```

`deploy_hf_space.py` validates the local artifacts, assembles `build/hf-space/`
(`README.md` with `sdk: gradio`, `app.py`, `requirements.txt`, `src/`, `artifacts/`),
creates the Gradio Space on `zero-a10g` hardware, uploads the folder (weights via HF LFS)
and prints the app URL. Re-run after any change to publish an update. `--staging-only`
just prepares the folder; `--repo-id` / `--private` override the target.

Call it when needed (free Spaces cold-start on the first visit after idling):

```python
# pip install gradio_client
from gradio_client import Client, handle_file

client = Client("neuronsbyisshu/sketch-photo-retrieval")
cards_html, table_md = client.predict(
    handle_file(r"D:\FS2K\sketch\sketch1\sketch0970.jpg"), 5, api_name="/search"
)
print(table_md)
```

- Web UI at `/` (Search + Model & metrics tabs); API endpoint name `/search`
- Runs `VECTOR_BACKEND=memory` and `SERVE_PHOTOS=0`; weights + embeddings are uploaded
  with the Space repo (no runtime download)
- Verified live: `sketch0970.jpg` → top-1 `photo1/image0970`, cosine **0.5362**
- ZeroGPU build constraints handled in `deploy/hf-space/`: `requirements.txt` pins
  `torch==2.13.0` + `torchvision==0.28.0` (no `facenet-pytorch`, whose metadata pins
  `torch<2.3.0`); `app.py` installs `facenet-pytorch==2.6.0` at startup with
  `pip install --no-deps --target <tmp>` and binds a hidden, never-clicked `@spaces.GPU`
  stub button (ZeroGPU refuses to start without one; it is never called)

## Run with Docker + pgvector

```powershell
docker compose up --build
```

- `db` = `pgvector/pgvector:pg16`; the API seeds it from `artifacts/test_embeddings_finetuned.npz`
  on first start and creates an HNSW index with `vector_cosine_ops`
- `api` serves on `http://localhost:8000` with `VECTOR_BACKEND=pgvector`
- artifacts (`./artifacts`) and FS2K (`${FS2K_ROOT:-D:/FS2K}`) are mounted read-only at runtime,
  not baked into the image — so the image stays small and can be published without the
  research-licensed weights/data

The published image (Docker Hub) is `sketch-photo-retrieval`; run it with the same two mounts:

```powershell
docker run --rm -p 8000:8000 `
  -e VECTOR_BACKEND=pgvector `
  -e DATABASE_URL=postgresql://sketch2photo:sketch2photo@host.docker.internal:5433/sketch2photo `
  -e FS2K_ROOT=/data/FS2K `
  -v ${PWD}/artifacts:/app/artifacts:ro `
  -v D:/FS2K:/data/FS2K:ro `
  <dockerhub-user>/sketch-photo-retrieval:latest
```

### GitHub Actions → Docker Hub

`.github/workflows/docker-publish.yml` runs tests on every push/PR and, on `main` or a `v*` tag,
builds `docker/Dockerfile` and pushes to Docker Hub. Add two repository secrets
(Settings → Secrets and variables → Actions):

| Secret | Value |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub access token (Read & Write) |

Only source code, docs, tests and Docker/CI files are committed to GitHub; `data/` and
`artifacts/` are gitignored (see `.gitignore`).

## Roadmap

- [x] Phase 0 — environment & repo scaffold
- [x] Phase 1 — EDA, pairing, identity-disjoint splits (Kaggle notebook)
- [x] Phase 2 — baseline: frozen VGGFace2 encoder → embeddings → Rank-1 / Rank-5
- [x] Phase 3 — domain adaptation: ArcFace + cross-modal alignment fine-tune
- [x] Phase 4 — evaluation: bootstrap CIs, per-style slices, error analysis, t-SNE
- [x] Phase 5 — deployment: FastAPI + pgvector + Docker demo, Hugging Face Gradio Space (ZeroGPU free tier, artifacts only)
- [x] Phase 6 — resume write-up & interview prep
