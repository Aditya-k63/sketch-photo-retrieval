FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# CPU-only PyTorch wheels keep the image much smaller than default CUDA wheels.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[serve]"

COPY scripts ./scripts

# Model weights, embeddings and the FS2K dataset are NOT baked into the image:
# they are research-licensed, large, and kept out of git. Mount them at runtime:
#   -v <path>/artifacts:/app/artifacts:ro -v <path>/FS2K:/data/FS2K:ro
RUN mkdir -p /app/artifacts

EXPOSE 8000

CMD ["uvicorn", "sketch2photo.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
