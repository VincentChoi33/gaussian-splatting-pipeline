#!/usr/bin/env bash
# Run after installing requirements-gpu.lock in an isolated Python environment.
set -euo pipefail
src=$(cd "${1:?Pass the directory created by fetch_sources.sh}" && pwd)
export MAX_JOBS="${MAX_JOBS:-2}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9+PTX}"
export CXXFLAGS="${CXXFLAGS:-} -g0"
install=(python -m pip install --no-build-isolation --no-index --no-deps --no-cache-dir)

build() {
    case "$1" in
        frontends)
            # HLoc locates SuperPoint relative to the source tree.
            "${install[@]}" "$src/lightglue" -e "$src/hloc"
            python -m pip check
            python -c 'import torch, torchvision, pycolmap, hloc.extractors.superpoint, hloc.matchers.lightglue; print(torch.__version__, torchvision.__version__, pycolmap.__version__)'
            ;;
        knn|raster|gsplat)
            echo "Compiling $1 for $TORCH_CUDA_ARCH_LIST (MAX_JOBS=$MAX_JOBS)"
            "${install[@]}" -v "$src/$1"
            ;;
        *) echo "Unknown GPU package: $1" >&2; exit 2 ;;
    esac
}
if [[ ${2:-all} == all ]]; then
    for package in frontends knn raster gsplat; do
        build "$package"
    done
    python -m pip check
else
    build "$2"
fi
