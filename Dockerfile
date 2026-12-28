# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.4.1-devel-ubuntu22.04@sha256:da815fa46154e956ca8c2027c516a4a77aff3a860f5260bba875ad99da5075e6 AS cuda
FROM ubuntu:22.04 AS python-base

# Use the same Python distribution at build and runtime.
COPY --from=ghcr.io/astral-sh/uv:0.12.3@sha256:2d890623d310b57771ce840f0da5eed5fc6d657da05ffaa45d82797b53fa3abc /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=1800 \
    VIRTUAL_ENV=/opt/gsplat \
    PATH=/opt/gsplat/bin:$PATH
RUN test "$(dpkg --print-architecture)" = amd64 && uv --version
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12.13 --managed-python --seed /opt/gsplat && python --version

FROM python-base AS build-tools
# pyliblzfse is distributed as source. Compile it in the dependency stage.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates git && rm -rf /var/lib/apt/lists/*

FROM build-tools AS sources
COPY docker/fetch_sources.sh /tmp/fetch_sources.sh
RUN bash /tmp/fetch_sources.sh /opt/gs-src

FROM build-tools AS python-deps
COPY docker/requirements-gpu.lock /tmp/gpu.lock
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/gsplat/bin/python -r /tmp/gpu.lock && python -m pip check

FROM cuda AS cuda-tools
ENV VIRTUAL_ENV=/opt/gsplat \
    PATH=/opt/gsplat/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    GS_LIGHTNING_PATH=/opt/gs-src/lightning \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake ffmpeg git libgl1 libglib2.0-0 libgomp1 \
        libsm6 libxext6 libxrender1 && rm -rf /var/lib/apt/lists/* \
    && nvcc --version

FROM cuda-tools AS runtime-base
COPY --from=python-deps /opt/python /opt/python
COPY --from=python-deps /opt/gsplat /opt/gsplat
COPY --from=sources /opt/gs-src /opt/gs-src
COPY docker/install_gpu.sh /opt/install_gpu.sh
RUN --network=none bash /opt/install_gpu.sh /opt/gs-src frontends

# Build native modules ahead of time. No visible device is required at build time.
FROM runtime-base AS native
ARG TORCH_CUDA_ARCH_LIST="8.6;8.9+PTX"
ARG MAX_JOBS=2
RUN --network=none bash /opt/install_gpu.sh /opt/gs-src knn
RUN --network=none bash /opt/install_gpu.sh /opt/gs-src raster
RUN --network=none bash /opt/install_gpu.sh /opt/gs-src gsplat

FROM native AS pipeline
WORKDIR /app
COPY pyproject.toml README.md LICENSE pipeline.py ./
COPY pipeline/ pipeline/
COPY configs/ configs/
COPY scripts/verify_gpu.py scripts/verify_gpu.py
RUN --network=none python -m pip install --no-index --no-build-isolation --no-deps . \
    && python -m pip check && gs-pipeline --help \
    && python scripts/verify_gpu.py --build-only
ENTRYPOINT ["gs-pipeline"]
