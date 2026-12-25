---
title: Sketch Photo Retrieval
emoji: 🎨
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Sketch-to-photo face retrieval API and demo
---

# Sketch → Photo Face Retrieval

Cross-domain face retrieval: upload an artist's sketch and the app ranks the most
similar identities in a 1,046-photo gallery using cosine similarity over L2-normalised
512-d embeddings.

Fine-tuned InceptionResnetV1 (VGGFace2 pretrained) with ArcFace + cross-modal alignment:
**57.74% Rank-1** / **82.22% Rank-5** / MRR **0.685** on the FS2K test split
(vs 16.73% Rank-1 frozen baseline; random chance 0.096%).

## How it works

- The Gradio Space runs on free ZeroGPU hardware but does inference on **CPU** (~0.2–0.5 s
  per query), so it never consumes ZeroGPU quota.
- Model weights (`best_arcface.pt`, 108.6 MB), precomputed test embeddings
  (`test_embeddings_finetuned.npz`, 3.8 MB) and `metrics.json` are baked into the Space repo.
- The upload is preprocessed exactly as in training: RGB → Resize(160×160) → Normalize(0.5, 0.5).
- Build notes (ZeroGPU): `requirements.txt` pins `torch==2.13.0` + `torchvision==0.28.0`
  (the versions preinstalled by the ZeroGPU image). `facenet-pytorch==2.6.0` cannot be
  listed there because its metadata pins `torch<2.3.0`; `app.py` installs it at startup
  with `pip install --no-deps --target <tmp>` instead. ZeroGPU also requires at least one
  `@spaces.GPU` function bound to a Gradio event, so `app.py` binds a hidden, never-clicked
  stub button — no GPU is ever allocated.

## Use it

**Web UI:** open the Space and upload a sketch in the *Search* tab. The *Model & metrics*
tab shows the evaluation numbers.

**Python client:**

```python
from gradio_client import Client, handle_file

client = Client("neuronsbyisshu/sketch-photo-retrieval")
cards_html, table_md = client.predict(handle_file("sketch.jpg"), 5, api_name="/search")
print(table_md)
```

**HTTP API:** Gradio exposes the same function at
`POST https://neuronsbyisshu-sketch-photo-retrieval.hf.space/gradio_api/call/search`
(use `gradio_client` for the two-step upload/call protocol).

## Licence note

The FS2K dataset is **research-only** and is not redistributed here. This Space ships only
the fine-tuned model weights, precomputed embeddings and evaluation metrics, so results
show the matched identity and cosine similarity only (no gallery photos). Run the project
locally with your own copy of FS2K to see matched photos.

Source code: <https://github.com/Aditya-k63/sketch-photo-retrieval>
