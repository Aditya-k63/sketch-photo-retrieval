"""Inference encoder for the fine-tuned sketch->photo model.

Loads the InceptionResnetV1 backbone from the ArcFace training checkpoint and
reproduces training-time preprocessing exactly:

    PIL RGB -> Resize((160, 160)) -> ToTensor -> Normalize(0.5, 0.5)

Any mismatch here (wrong size, wrong normalization, BGR, grayscale) silently
degrades retrieval quality even though the checkpoint is unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from sketch2photo import paths

IMG_SIZE = 160
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def eval_transform() -> transforms.Compose:
    """Deterministic evaluation transform (must match the Kaggle eval_tf)."""
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


class SketchEncoder:
    """Wraps the fine-tuned InceptionResnetV1 backbone (ArcFace head is dropped)."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        from facenet_pytorch import InceptionResnetV1

        checkpoint = Path(checkpoint or paths.ARTIFACTS_DIR / "best_arcface.pt")
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}\n"
                "Download best_arcface.pt from the Kaggle notebook output into artifacts/."
            )

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        # The training backbone was built with pretrained="vggface2", so its state
        # dict includes the unused ImageNet-style `logits.*` classifier. Drop it:
        # the serving backbone is built with pretrained=None and has no logits.
        backbone_state = {
            key.removeprefix("backbone."): value
            for key, value in ckpt["state_dict"].items()
            if key.startswith("backbone.") and not key.startswith("backbone.logits.")
        }
        if not backbone_state:
            raise ValueError("Checkpoint has no 'backbone.*' weights")

        backbone = InceptionResnetV1(pretrained=None, classify=False)
        backbone.load_state_dict(backbone_state)
        self.model = backbone.eval().to(self.device)
        self.transform = eval_transform()

    @torch.no_grad()
    def embed_image(self, image: Image.Image) -> np.ndarray:
        """One image -> L2-normalised 512-d embedding."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        emb = F.normalize(self.model(tensor).float(), dim=1)
        return emb[0].cpu().numpy()

    @torch.no_grad()
    def embed_paths(self, image_paths, batch_size: int = 64) -> np.ndarray:
        """Many image paths -> (N, 512) L2-normalised embeddings."""
        out: list[np.ndarray] = []
        batch: list[torch.Tensor] = []
        for path in image_paths:
            with Image.open(path) as im:
                batch.append(self.transform(im.convert("RGB")))
            if len(batch) == batch_size:
                out.append(self._embed_batch(batch))
                batch = []
        if batch:
            out.append(self._embed_batch(batch))
        if not out:
            return np.empty((0, 512), dtype=np.float32)
        return np.concatenate(out, axis=0)

    def _embed_batch(self, tensors: list[torch.Tensor]) -> np.ndarray:
        x = torch.stack(tensors).to(self.device)
        emb = F.normalize(self.model(x).float(), dim=1)
        return emb.cpu().numpy()
