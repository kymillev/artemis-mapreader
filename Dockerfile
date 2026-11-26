# CUDA PyTorch image
# 2.14.1 is the last release with CUDA 12.6 wheels (Python 3.12)
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/

ENV DEBIAN_FRONTEND=noninteractive \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_TORCH_BACKEND=cu126

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        g++ \
        gdal-bin \
        libgdal-dev \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml /workspace/pyproject.toml
COPY artemis /workspace/artemis
COPY maptext_torch /workspace/maptext_torch

# osgeo must match libgdal.
RUN uv pip install -e /workspace && \
    uv pip install "gdal==$(gdal-config --version)"

RUN id 1000 >/dev/null 2>&1 || useradd --create-home --uid 1000 --shell /bin/bash artemis
USER 1000

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser"]
