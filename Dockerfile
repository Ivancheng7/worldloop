# syntax=docker/dockerfile:1
# Reproducible WorldLoop container (CPU default; override TORCH_INDEX_URL for CUDA).
# Examples:
#   CPU build:  docker build -t worldloop:cpu .
#   CUDA build: docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 -t worldloop:cu124 .

FROM python:3.10-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG INSTALL_EXTRAS=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WORLDLOOP_MIN_FREE_VRAM_GB=0

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PyTorch / torchvision from the selected index first for clean layer caching.
RUN python -m pip install --upgrade pip \
    && pip install --index-url "${TORCH_INDEX_URL}" "torch>=2.4" "torchvision>=0.19"

COPY pyproject.toml README.md LICENSE ./
COPY worldloop ./worldloop
COPY scripts ./scripts

RUN if [ -n "${INSTALL_EXTRAS}" ]; then \
        pip install ".[${INSTALL_EXTRAS}]"; \
    else \
        pip install "."; \
    fi

ENTRYPOINT ["worldloop"]
CMD ["--help"]
