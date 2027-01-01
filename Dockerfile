# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.5.1-devel-ubuntu22.04@sha256:45a781aa4eba7fee37221327b9f1b07cb1ed4c796c54041ece74c9566e5c3122 AS cuda
FROM ubuntu:22.04 AS python-base

# Use the same Python distribution at build and runtime.
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=1800 \
    VIRTUAL_ENV=/opt/gsplat \
    PATH=/opt/gsplat/bin:$PATH
RUN test "$(dpkg --print-architecture)" = amd64 && uv --version
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12.16 --managed-python --seed /opt/gsplat && python --version

FROM python-base AS build-tools
# pyliblzfse is distributed as source. Compile it in the dependency stage.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates git && rm -rf /var/lib/apt/lists/*

FROM build-tools AS sources
COPY docker/fetch_sources.sh /tmp/fetch_sources.sh
RUN bash /tmp/fetch_sources.sh /opt/gs-src

# The upstream OpenCV wheel includes another FFmpeg build. Video ingest uses
# /usr/bin/ffmpeg, so compile the image-processing library without that backend.
FROM build-tools AS opencv-wheel
ARG OPENCV_JOBS=3
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        cmake ninja-build && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip \
    CMAKE_BUILD_PARALLEL_LEVEL="$OPENCV_JOBS" \
    CMAKE_ARGS="-DWITH_FFMPEG=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF" \
    python -m pip wheel -v --no-deps -w /opt/wheels \
        "opencv-python @ https://files.pythonhosted.org/packages/24/a2/97d6867da049747d3cd39ddddbe31d421eec42a2f4edadd2e20d5a84b1da/opencv_python-5.1.0.95.tar.gz#sha256=3d4a901a458e9503c92610f237850cfc970c66b3f1cc94f45f2942715280ebab"

FROM build-tools AS python-deps
COPY docker/requirements-gpu.lock /tmp/gpu.lock
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,from=opencv-wheel,source=/opt/wheels,target=/opt/wheels \
    uv pip install --python /opt/gsplat/bin/python -r /tmp/gpu.lock /opt/wheels/*.whl \
    && python -m pip check

FROM cuda AS cuda-tools
ENV VIRTUAL_ENV=/opt/gsplat \
    PATH=/opt/gsplat/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    GS_LIGHTNING_PATH=/opt/gs-src/lightning \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        apt libapt-pkg6.0 libc-bin libc-dev-bin libc6 libc6-dev \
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
# Apply Ubuntu updates to the final image without changing the pinned CUDA
# packages from NVIDIA's separate repository. Refresh this layer on rebuilds.
RUN apt-get -o Dir::Etc::sourceparts=- update \
    && DEBIAN_FRONTEND=noninteractive apt-get -o Dir::Etc::sourceparts=- \
        upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE pipeline.py ./
COPY pipeline/ pipeline/
COPY configs/ configs/
COPY scripts/verify_gpu.py scripts/verify_gpu.py
RUN --network=none python -m pip install --no-index --no-build-isolation --no-deps . \
    && python -m pip check && gs-pipeline --help \
    && python scripts/verify_gpu.py --build-only
ENTRYPOINT ["gs-pipeline"]
