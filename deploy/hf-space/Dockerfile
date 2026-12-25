FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VECTOR_BACKEND=memory \
    SERVE_PHOTOS=0

WORKDIR /app

# CPU-only PyTorch wheels, pinned to the stack verified locally.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.2.2 torchvision==0.17.2

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[serve]" "numpy<2"

# Model weights + precomputed test embeddings are baked into the Space image
# (uploaded by scripts/deploy_hf_space.py, ~113 MB, stored via HF LFS).
COPY artifacts ./artifacts

# Hugging Face Spaces runs containers as a non-root user; make the app readable.
RUN useradd --create-home --uid 1000 appuser && chmod -R a+rX /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "sketch2photo.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
