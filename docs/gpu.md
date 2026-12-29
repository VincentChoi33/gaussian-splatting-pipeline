# Build and verify the CUDA stack

This path targets Linux x86-64. Use the [CPU demo](../README.md#try-the-cpu-demo-no-datasets-or-gpu)
for a small offline example after installing the CPU dependencies. A local
Docker build cannot establish GPU correctness or reproduce the historical PSNR.

## What is pinned

| Component | Selection |
| --- | --- |
| CUDA developer image | `nvidia/cuda:13.4.3-devel-ubuntu22.04` |
| Python | CPython 3.12 (3.12.16 in Docker) |
| PyTorch and torchvision | [2.16.0+cu134](https://download.pytorch.org/whl/cu134/torch/) and [0.29.2+cu134](https://download.pytorch.org/whl/cu134/torchvision/) |
| Training | [Gaussian Splatting Lightning](https://github.com/yzslab/gaussian-splatting-lightning/tree/ebc2e44886725a5270ff931fd029de6d541ce694), [Lightning 2.6.6](https://pypi.org/project/lightning/2.6.6/), [renderer-specific gsplat fork](https://github.com/yzslab/gaussian-splatting-lightning/blob/ebc2e44886725a5270ff931fd029de6d541ce694/requirements/gsplat.txt) |
| Reconstruction | HLoc and LightGlue at fixed commits, pycolmap 4.2.1, one OpenCV package |

The training framework imports fork-specific modules including
`gsplat.sh_decomposed` and `gsplat.v0_interfaces`. Installing a stock gsplat
wheel or reinstalling the trainer's default requirements can break this stack.
[Source revisions](../docker/fetch_sources.sh) include submodules resolved from
their parents. Inspect `/opt/gs-src/sources.txt` in the image for all nine IDs.
The [top-level requirements](../requirements-gpu.txt) and
[resolved versions](../docker/requirements-gpu.lock) are separate from the CPU
installation. The two PyTorch wheel URLs include SHA-256 digests. A new lock
needs a fresh build and GPU check. For this lock the resolver command was:

```bash
uv pip compile requirements-gpu.txt --python 3.12 --python-version 3.12 \
  --python-platform x86_64-manylinux_2_35 --index-url https://pypi.org/simple \
  --no-header --no-annotate -o docker/requirements-gpu.lock
```

## Docker

The Docker build uses uv 0.14.0. It builds OpenCV 5.1.0.95 from a SHA-256
checked source archive without OpenCV's private FFmpeg backend. This avoids
shipping a second copy of the media libraries. The pipeline's video ingest
uses the system `ffmpeg` command. If you use `cv2.VideoCapture` directly,
do not assume its codec support is the same as a prebuilt PyPI wheel.

To keep memory use low when building OpenCV, add `--build-arg OPENCV_JOBS=1`.
The normal CPU and Conda installs use a PyPI wheel and do not inherit this
container-specific change. The final Ubuntu package refresh excludes the
NVIDIA package repository so it cannot silently select a different toolkit.
For a fresh OS package check, rebuild the final stage without reusing its cache.


From the repository root, on a machine with Docker BuildKit, allow space for
the developer image, Python wheels, build cache and compiler processes. The
first build needs network access for public packages and sources. To limit peak
memory set `--build-arg MAX_JOBS=1`. Select the target's
[compute capability](https://developer.nvidia.com/cuda-gpus) before building.

```bash
docker build --platform linux/amd64 --progress=plain \
  --build-arg TORCH_CUDA_ARCH_LIST="8.6;8.9+PTX" -t gsplat-pipeline .
docker run --rm --platform linux/amd64 --network none --entrypoint python gsplat-pipeline scripts/verify_gpu.py --build-only
docker run --rm --platform linux/amd64 --network none gsplat-pipeline check-sh
```

The install check loads binary extensions, inspects CUDA code with
`cuobjdump` and verifies toolkit versions. It runs torchvision NMS and a
three-point pycolmap projection on CPU, checks HLoc's actual configuration
keys and constructs a synthetic camera and Gaussian. It passes the pipeline's
default fit arguments to Lightning with `--print_config`. The output explicitly
marks the GPU untested.

The default profile selects GSplatV1Renderer. The pipeline
sets 30,000 steps and an explicit save list of 7,000 and 30,000. Keep
`train.phase_overrides` empty unless a custom trainer implements
`pipeline_overrides`. The pinned CLI has no multi-phase setting.

On a Linux host with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and a [driver compatible with the image and target GPU](https://docs.nvidia.com/deploy/cuda-compatibility/),
run the same image with GPU access:

```bash
docker run --rm --platform linux/amd64 --network none --gpus all --entrypoint python gsplat-pipeline scripts/verify_gpu.py
```

A successful run reports the device, CUDA NMS, 1,728 mean squared neighbour
distances checked against a CPU search, RGB sums and gradients from both GSplatV1 and vanilla renderers. The check
exits nonzero for a missing GPU, missing native kernels, invalid output or
bad gradients. It does not run model inference, SfM, full training or any
dataset benchmark. Keep the image ID, target architecture, driver version and
complete output with any GPU validation record.

## Conda alternative

Use a fresh Linux x86-64 environment from the repository root with CUDA 13.4.3
developer tools (including `nvcc`), a compatible C++20 host compiler, and
OpenCV's system libraries installed. Set `CUDA_HOME` if your toolkit is outside
`/usr/local/cuda`. The environment file installs Python dependencies before
the native builds. The source directory must be new.

```bash
conda env create -f environment.yml
conda activate gsplat
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="8.6;8.9+PTX"
export GS_LIGHTNING_PATH="$CONDA_PREFIX/gs-src/lightning"
bash docker/fetch_sources.sh "$CONDA_PREFIX/gs-src"
bash docker/install_gpu.sh "$CONDA_PREFIX/gs-src"
python -m pip install --no-index --no-build-isolation --no-deps .
python -m pip check
python scripts/verify_gpu.py --build-only
python scripts/verify_gpu.py
```

Restore `GS_LIGHTNING_PATH` when you reactivate this environment. The Conda
path uses the same lock and source scripts, with host-provided build tools.

## Real scenes require additional files

Only load trusted local checkpoints. The pinned trainer uses a single
device by default. The offline tests do not cover distributed checkpoint
loading, untrusted models or inputs.


The image deliberately excludes pretrained weights. The pinned HLoc extractor
looks for `models/weights/superpoint_v1.pth` in `hloc/third_party/SuperGluePretrainedNetwork`.
Use only weights and input data you have permission to use. The default
matcher and training metrics can also request LightGlue and AlexNet weights via
Torch Hub. For offline work prepare a compatible local cache in advance.
Review each [upstream license](../README.md#pipeline-overview) before use or
redistribution, including the restrictions on the Inria and SuperPoint code.

Example with an authorized input file, prepared model files and a new output
directory. Run this separately from the synthetic checks.

```bash
mkdir -p output
docker run --rm --platform linux/amd64 --gpus all --network none \
  --mount type=bind,src="$PWD/video.mp4",dst=/input/video.mp4,readonly \
  --mount type=bind,src="$PWD/output",dst=/output \
  --mount type=bind,src="$PWD/weights",dst=/opt/gs-src/hloc/third_party/SuperGluePretrainedNetwork/models/weights,readonly \
  --mount type=bind,src="$PWD/torch-cache",dst=/root/.cache/torch,readonly \
  gsplat-pipeline run -i /input/video.mp4 -o /output -n scene
```
