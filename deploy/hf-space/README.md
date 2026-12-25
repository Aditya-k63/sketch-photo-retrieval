---
title: Sketch Photo Retrieval
emoji: 🎨
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
short_description: Sketch-to-photo face retrieval API and demo
---

# Sketch → Photo Face Retrieval

Cross-domain face retrieval: upload an artist's sketch and the service ranks the most
similar identities in a 1,046-photo gallery using cosine similarity over L2-normalised
512-d embeddings.

Fine-tuned InceptionResnetV1 (VGGFace2 pretrained) with ArcFace + cross-modal alignment:
**57.74% Rank-1** / **82.22% Rank-5** / MRR **0.685** on the FS2K test split
(vs 16.73% Rank-1 frozen baseline; random chance 0.096%).

## What this Space serves

- `GET /` — upload a sketch and see the top-k matches (identity, similarity, style)
- `POST /search?top_k=5` — multipart upload of a sketch image → JSON results
- `GET /photo/{identity}` — gallery photo, **disabled here** (see licence note)
- `GET /health` — backend, gallery size, device, photo-serving flag
- `GET /metrics` — evaluation numbers (Rank-1 / Rank-5 / MRR, per-style slices)
- `GET /docs` — interactive OpenAPI docs

### Call it from the command line

```bash
curl -X POST "https://<space-subdomain>.hf.space/search?top_k=5" \
  -F "file=@sketch.jpg"
```

```json
{
  "backend": "memory",
  "top_k": 5,
  "results": [
    {"rank": 1, "identity": "photo1/image0970", "similarity": 0.536, "style": 1, "photo_url": null}
  ]
}
```

## Licence note

The FS2K dataset is **research-only** and is not redistributed here. This Space ships only
the fine-tuned model weights, precomputed test embeddings and evaluation metrics, so
`photo_url` is `null` and `/photo/...` returns 404. Run the project locally with your own
copy of FS2K (see the GitHub repository) to see gallery photos.

Source code: <https://github.com/Aditya-k63/sketch-photo-retrieval>
