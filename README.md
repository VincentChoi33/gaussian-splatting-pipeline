# Gaussian Splatting Pipeline

[![CI](https://github.com/VincentChoi33/gaussian-splatting-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/VincentChoi33/gaussian-splatting-pipeline/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

How much detail do you lose when a 3D scene has to fit into 30 MB?
In the recorded MeetingRoom run, a 271 MB PLY was compressed to 30 MB. Image
quality fell from 28.25 to 21.52 dB PSNR against the reference view.

[One-point check without PyTorch](#check-one-gaussian) · [Run the CPU demo](#try-the-cpu-demo-no-datasets-or-gpu) · [See the full benchmark](#benchmark-results) · [Inspect the saved numbers](benchmarks/results/reported_rtx4090.json)

## Results

### Visual Comparison

These historical runs used an RTX 4090 and 30,000 training steps.
Each row shows a single viewpoint. Higher PSNR means closer pixel agreement
with the reference. Click any image to inspect it at full size.

### MeetingRoom · 69 images

<table>
<tr><th>Original PLY</th><th>SH0 + f16</th><th>SH0 + f16, half the points</th></tr>
<tr><td width="33%"><img src="assets/meetingroom_original.jpg" alt="MeetingRoom rendered at 271 MB" width="280"></td><td width="33%"><img src="assets/meetingroom_sh0_f16.jpg" alt="MeetingRoom rendered at 61 MB" width="280"></td><td width="33%"><img src="assets/meetingroom_sh0_f16_ds50.jpg" alt="MeetingRoom rendered at 30 MB" width="280"></td></tr>
<tr><td align="center">271 MB · 28.25 dB</td><td align="center">61 MB · 23.27 dB</td><td align="center">30 MB · 21.52 dB</td></tr>
</table>

[Reference photograph](assets/meetingroom_gt.jpg) · Smallest export vs. original · **88.9% smaller**, **6.73 dB lower**.

### Office · 416 images

<table>
<tr><th>Original PLY</th><th>SH0 + f16</th><th>SH0 + f16, half the points</th></tr>
<tr><td width="33%"><img src="assets/office_original.jpg" alt="Office rendered at 217 MB" width="280"></td><td width="33%"><img src="assets/office_sh0_f16.jpg" alt="Office rendered at 45 MB" width="280"></td><td width="33%"><img src="assets/office_sh0_f16_ds50.jpg" alt="Office rendered at 22 MB" width="280"></td></tr>
<tr><td align="center">217 MB · 26.07 dB</td><td align="center">45 MB · 23.82 dB</td><td align="center">22 MB · 21.79 dB</td></tr>
</table>

[Reference photograph](assets/office_gt.jpg) · Smallest export vs. original · **89.9% smaller**, **4.28 dB lower**.

**My contribution.** I built the workflow connecting image selection,
reconstruction, training, [PLY compression](pipeline/compress.py) and
[per-scene reports](pipeline/report.py). COLMAP, LightGlue, Gaussian
Splatting Lightning and gsplat supply the underlying reconstruction
and training tools. The pipeline records each stage so a partial run can
be checked without implying that training happened.

**Choosing a budget.** For MeetingRoom, keeping all points after pruning
and removing view-dependent color terms gave a 61 MB export. Halving the
remaining points saved another 31 MB and cost 1.75 dB. The 61 MB option keeps more detail, while the 30 MB option fits a tighter
transfer budget.
The trade-off differs in Office. Check it again for a new scene.

**Evidence boundary.** The [historical benchmark](benchmarks/README.md) lacks a
complete environment lock and source revision. These are historical
measurements. The current CLI rounds selected values to half precision
but writes float32 PLY fields for compatibility. The CPU demo below
uses synthetic inputs and does not reproduce these scene scores.

## Check one Gaussian

A file can have the right point count and byte size while assigning the
wrong coefficients to green and blue. The SH0 demo drops all directional
terms, so it cannot detect this mistake. This small check keeps one band.

From the repository root, use Python 3.12. The check needs just NumPy and
plyfile. It runs on CPU with one generated point and no checkpoint.

```sh
python3.12 -m venv .venv-sh
. .venv-sh/bin/activate
python -m pip install "numpy>=1.26,<3" "plyfile>=1.0,<2"
python -m pipeline.check_sh
```

Look for **9/9 slots verified**. The input uses distinct IDs for each of
15 coefficients per channel. The [check](pipeline/check_sh.py) reads the
binary output directly. An installed package also exposes `gs-pipeline check-sh`.

| SH3 reduced to SH1 | Red | Green | Blue |
| --- | --- | --- | --- |
| Earlier result on a channel-major file | 101–103 | 104–106 | 107–109 |
| Correct channel prefixes | 101–103 | 201–203 | 301–303 |

These are synthetic field IDs. They say nothing about scene quality.
[File layout, compatibility and migration](docs/sh-layout.md) explains when
older files need an explicit input option.

## Try the CPU demo (no datasets or GPU)

From a fresh clone, install the CPU build of PyTorch and the pipeline, then run
an installed CLI command from any directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch>=2.1,<3"
python -m pip install .
python -m pip check
gs-pipeline demo --output ./output/cpu-demo
```

Use a new or empty output directory. The smoke test always uses the packaged
defaults, with no `--config` override. The demo generates four small synthetic
images, runs real ingest and view selection, and compresses a separate 64-point
synthetic SH3 Gaussian PLY. The default settings prune eight points and retain
56, or 28 with 50% downsampling. Inspect the generated `report/summary.md`,
`report/metrics.json`, `report/decision_trace.json`, and
`report/demo_manifest.json` for exact stage scope and file sizes.

This is a deterministic **CPU smoke test**, not a reconstructed scene, a trained
model, or a rendering/quality benchmark. It does not run COLMAP, LightGlue,
training, export, or a renderer. The [CI runs](https://github.com/VincentChoi33/gaussian-splatting-pipeline/actions/workflows/ci.yml)
include an installed-wheel check that executes the demo outside the checkout and
upload the reports and synthetic PLY files as a small downloadable artifact.

## Highlights

- End-to-end workflow: ingest → select → reconstruct → train → export → compress → report
- Default `train.profile: default` is the repo's quality-first preset, keeping the high-quality path reproducible without extra flags
- Optional pose priors can be supplied at ingest time and are used downstream when valid
- Each scene now records stage metadata plus a final report directory for smoke-checkable outputs
- Commercial-friendly components are preferred, with third-party license boundaries documented explicitly
- Additional `scripts/experiment_*` utilities are preserved for research work and may require local path edits

See the [architecture](docs/architecture.md) and
[benchmark evidence contract](benchmarks/README.md) for the boundaries behind
the headline results.

## Pipeline Overview

```
LightGlue (SfM) → Lightning + GSplatV1Renderer (Training) → Post-Processing Compression
```

| Component | Role | License |
|-----------|------|---------|
| [COLMAP](https://github.com/colmap/colmap) | Structure-from-Motion | BSD |
| [LightGlue](https://github.com/cvg/LightGlue) | Feature matching for SfM | Apache 2.0 |
| [gaussian-splatting-lightning](https://github.com/yzslab/gaussian-splatting-lightning) | Training framework | MIT, with separately licensed third-party components |
| [gsplat fork](https://github.com/yzslab/gsplat/tree/bece115464076aa2f44123e426161a79818d32e2) | GSplatV1Renderer CUDA kernels | Apache 2.0 |
| [simple-knn](https://github.com/yzslab/simple-knn/tree/44f764299fa305faf6ec5ebd99939e0508331503) and [rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization/tree/59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d) | Neighbour search and vanilla rendering | Research and evaluation restrictions apply |
| [SuperPoint code](https://github.com/magicleap/SuperGluePretrainedNetwork/blob/ddcf11f42e7e0732a0c4607648f9448ea8d73590/LICENSE) | HLoc feature extraction | Separate academic or non-profit license |
| Post-processing scripts | Compression | Apache 2.0 (this repo) |

This repository is Apache 2.0. Before commercial deployment, review the exact
revisions and licenses of all upstream code, CUDA components, trained models,
and input datasets. The pinned environment improves reproducibility; it is not
a substitute for a deployment-specific license review.

## End-to-End Pipeline

### Installation

**Docker for Linux x86-64**

The build compiles three CUDA extensions and checks the installed tools offline.
It can run without a GPU. The second command needs a compatible NVIDIA driver,
GPU and NVIDIA Container Toolkit. Both commands use synthetic checks only.

```bash
docker build --platform linux/amd64 -t gsplat-pipeline .
docker run --rm --platform linux/amd64 --network none --gpus all --entrypoint python gsplat-pipeline scripts/verify_gpu.py
```

The default `8.6;8.9+PTX` includes native code for the benchmark RTX 4090.
To build only for compute capability 8.9 and newer PTX targets, add
`--build-arg TORCH_CUDA_ARCH_LIST=8.9+PTX` to the build. The GPU check must
report the device, 1,728 KNN points and both renderers' gradients. To inspect
the installation without executing any CUDA kernels, run:

```bash
docker run --rm --platform linux/amd64 --network none --entrypoint python gsplat-pipeline scripts/verify_gpu.py --build-only
mkdir -p output
docker run --rm --platform linux/amd64 --network none \
  --mount type=bind,src="$PWD/output",dst=/out gsplat-pipeline demo --output /out/cpu-demo
```

See the [GPU setup guide](docs/gpu.md) for the pinned CUDA 13.4.3 and PyTorch
2.16.0 stack, Conda setup, model files required for a real scene, and limits of
these checks. The build fetches no scene data or pretrained weights for these checks.

**CPU development and tests:**
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch>=2.1,<3"
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -q
gs-pipeline --help
python scripts/validate_benchmarks.py
```

### Usage

**Full pipeline (video → reports + compressed PLY):**
```bash
python3 pipeline.py run --input video.mp4 --output ./output --name office
```

**Full pipeline (photos → reports + compressed PLY):**
```bash
python3 pipeline.py run --input ./photos --output ./output --name office
```

**Stage-by-stage workflow:**
```bash
# 1. Ingest: normalize video or photos into images/ and metadata/
python3 pipeline.py ingest -i video.mp4 -o ./output/office

# 2. Select: choose useful views into selected_images/
python3 pipeline.py select -o ./output/office

# 3. Reconstruct: LightGlue + COLMAP reconstruction
python3 pipeline.py reconstruct -i ./output/office/selected_images -o ./output/office

# 4. Train: 3DGS with the repo's quality-first `train.profile: default` preset
python3 pipeline.py train -o ./output/office -n office

# 5. Export: checkpoint → full PLY
python3 pipeline.py export -o ./output/office

# 6. Compress: prune + SH0 + f16 + downsample
python3 pipeline.py compress -i ./output/office/full.ply -o ./output/office

# 7. Report: aggregate metadata and write report artifacts
python3 pipeline.py report -o ./output/office
```

**Optional pose priors at ingest time:**
```yaml
ingest:
  pose_path: ./poses.json
```

If `ingest.pose_path` is set, the ingest stage copies that file into `metadata/input_poses.json`. Downstream stages use it when the pose data is valid; malformed or unusable priors are recorded in metadata instead of changing the CLI flow.

**Custom config:**
```bash
python3 pipeline.py --config my_config.yaml run -i video.mp4 -o ./output -n scene
```

**Compatibility aliases:**
```bash
python3 pipeline.py preprocess -i video.mp4 -o ./output/office
python3 pipeline.py sfm -i ./output/office/selected_images -o ./output/office
```

`preprocess` remains the old mental model for `ingest` + selection-ready capture prep, and `sfm` remains a compatibility alias for `reconstruct`. Use the new stage names for the golden path; keep the old names only when updating older notes or scripts.

### Output Structure

```
output/office/
├── images/                    # Ingested frames or copied photos
├── selected_images/           # View selection output for reconstruction
├── sparse/0/                  # Reconstruction result (cameras.bin, images.bin, points3D.bin)
├── training/                  # Checkpoints and logs
├── metadata/                  # Stage metadata JSON files
├── report/
│   ├── metrics.json           # Aggregated stage metrics
│   ├── decision_trace.json    # Artifact presence + pose / fallback decisions
│   └── summary.md             # Human-readable report summary
├── full.ply                   # Full Gaussian PLY (~200 MB)
├── compressed.ply             # SH0 + f16 (~40 MB, ~20%)
└── compressed_ds50.ply        # SH0 + f16 + DS50% (~20 MB, ~10%)
```

`metadata/` typically contains `capture_info.json`, `selection_metrics.json`, `coverage_summary.json`, `reconstruction_metrics.json`, `training_profile.json`, `training_metrics.json`, `export_report.json`, and `compression_report.json`, plus pose-related files when pose input is provided.

### Configuration

Default settings are bundled in `pipeline/default.yaml`; the matching
`configs/default.yaml` remains an editable example. The quality-first training
profile is likewise bundled in `pipeline/profiles/quality.yaml`, with its
matching example under `configs/lightning/quality_first/`. Tests keep both
example files aligned with their bundled defaults:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ingest.fps` | 2 | Frame extraction rate for video |
| `ingest.blur_filter` | true | Enable blur filtering during ingest |
| `ingest.pose_path` | null | Optional external pose priors JSON |
| `select.keep_ratio` | 1.0 | Keep all candidate frames unless configured otherwise |
| `reconstruct.feature` | `superpoint_max` | HLoc extractor configuration |
| `reconstruct.matcher` | `superpoint+lightglue` | HLoc matcher configuration |
| `train.profile` | default | Repo quality-first training preset (this key is the profile selector, not `quality`) |
| `train.max_steps` | 30000 | Training iterations |
| `compress.sh_degree` | 0 | Highest SH degree to retain (0 keeps DC only). See [file layout](docs/sh-layout.md). |
| `compress.downsample` | 0.5 | Keep ratio (0.5 = 50%) |
| `report.write_summary` | true | Write `report/summary.md` |

Compatibility config aliases still load:
- `preprocess.*` maps to the ingest/select mental model used by older configs.
- `sfm.*` maps to `reconstruct.*` for older reconstruction configs.

For new configs and docs, prefer `ingest`, `select`, and `reconstruct`.

## Benchmark Results

Tested on two indoor scenes with LightGlue SfM, 30k training steps, RTX 4090.

### Renderer Comparison

| Renderer | MeetingRoom (69 imgs) | Office (416 imgs) | License |
|----------|----------------------|-------------------|---------|
| VanillaRenderer (Inria) | 27.61 dB | 26.12 dB | **Non-commercial** |
| GSPlatRenderer (v0) | 27.23 dB | 26.06 dB | Apache 2.0 |
| **GSplatV1Renderer (v1)** | **28.25 dB** | **26.07 dB** | **Apache 2.0** |

In these two recorded runs, GSplatV1Renderer scored 0.64 dB higher than
VanillaRenderer in MeetingRoom and 0.05 dB lower in Office.

### Full Metrics (GSplatV1Renderer)

| Scene | PSNR | SSIM | LPIPS | Gaussians | PLY Size |
|-------|------|------|-------|-----------|----------|
| MeetingRoom | 28.25 | 0.807 | 0.497 | 1,202,575 | 271 MB |
| Office | 26.07 | 0.813 | 0.460 | 962,572 | 217 MB |

### Post-Processing Compression

The following measurements come from the published experiments. The current
`gs-pipeline compress` command prunes, reduces SH degree, optionally downsamples,
and then rounds values when `compress.float16` is enabled. The output PLY uses
32-bit fields for reader compatibility. Rounding alone leaves the bytes per
field unchanged. Set `compress.float16: false` for coordinates outside the
half-precision range or when preserving coordinate precision matters.
The compression report records both the stored type and the rounding mode.

Percentages below are calculated from the displayed sizes in MB. Keep the
compressed PLY files at the scene root when moving a result. Re-running
`gs-pipeline report` checks that directory for the listed outputs. The original
paths in the metadata are retained as a record of the run.

| Stage | MeetingRoom | % of original | Office | % of original |
|-------|-------------|---------------|--------|---------------|
| Original PLY | 271 MB | 100% | 217 MB | 100% |
| Pruned (opacity) | 268 MB | 98.9% | 198 MB | 91.2% |
| + SH deg 1 | 104 MB | 38.4% | 77 MB | 35.5% |
| + SH deg 0 (DC only) | 64 MB | 23.6% | 47 MB | 21.7% |
| + SH0 + float16 | 61 MB | 22.5% | 45 MB | 20.7% |
| + SH0 + f16 + DS 50% | **30 MB** | **11.1%** | **22 MB** | **10.1%** |

The original, SH0 + float16 and 50% downsampled sizes are also recorded in
[`benchmarks/results/reported_rtx4090.json`](benchmarks/results/reported_rtx4090.json).
It is deliberately marked `historical_reported` because the original run did
not preserve a complete environment lock and source revision.

### Comparison with Other Methods

| Method | MR Size | MR PSNR | OF Size | OF PSNR | Commercial |
|--------|---------|---------|---------|---------|------------|
| **This pipeline (GSplatV1)** | **271 MB** | **28.25** | **217 MB** | **26.07** | **Yes** |
| Lightning + Vanilla (Inria) | 291 MB | 27.61 | 267 MB | 26.12 | No |
| LightGaussian Prune (66%) | ~99 MB | 27.50 | ~91 MB | 25.50 | No |
| HAC++ | 6.2 MB | 19.96 | 6.2 MB | 25.24 | No |

## Quick Start

This optional path runs the individual upstream tools. For the packaged
workflow, use [End-to-End Pipeline](#end-to-end-pipeline).

### Prerequisites

- A configured [GPU environment](docs/gpu.md) with model files for the chosen stages

### 1. SfM with LightGlue + COLMAP

Prepare your COLMAP dataset with LightGlue feature matching. Output should contain `sparse/0/` with `cameras.bin`, `images.bin`, `points3D.bin`.

### 2. Training

```bash
# Use the checked-out framework and compiled gsplat fork from the GPU setup.
cd "$GS_LIGHTNING_PATH"

# Train with GSplatV1Renderer
python main.py fit \
    --config configs/gsplat_v1.yaml \
    --data.path /path/to/colmap/output \
    --output /path/to/output \
    -n my_scene \
    --model.save_ply true \
    --max_steps 30000 \
    --trainer.devices 1 \
    --trainer.enable_checkpointing true
```

The trained PLY will be saved at `<output>/<name>/point_cloud/iteration_30000/point_cloud.ply`.

### 3. Post-Processing Compression

```bash
pip install plyfile numpy

# Default: prune + SH0 + f16 (recommended, ~22% of original)
python scripts/compress.py input.ply output.ply

# With 50% downsampling (~11% of original)
python scripts/compress.py input.ply output.ply --downsample 0.5

# Keep SH degree 1 for some view-dependent effects (~37%)
python scripts/compress.py input.ply output.ply --sh-degree 1

# No compression, just prune
python scripts/compress.py input.ply output.ply --sh-degree 3 --no-f16
```

### Recommended compression presets

| Priority | Standalone script options | What to inspect |
| --- | --- | --- |
| Keep more points | `python scripts/compress.py in.ply out.ply` | SH0 keeps a single color per Gaussian. |
| Smaller transfer | `python scripts/compress.py in.ply out.ply --downsample 0.5` | Look for missing thin structures after downsampling. |
| Keep some directionality | `python scripts/compress.py in.ply out.ply --sh-degree 1` | Compare highlights from multiple viewpoints. |

### Additional Scripts

```bash
# Multi-stage compression with all intermediate outputs
python scripts/compress_stages.py input.ply output_dir/ scene_name

# Importance-based downsampling at various ratios (100/75/50/25/10/5%)
python scripts/downsample_gs.py input.ply output_dir/ scene_name

# Convert to .splat for web viewers (32 bytes/Gaussian)
python scripts/convert_splat.py input.ply output_dir/ scene_name

# SH-preserving compression with Morton sorting + gzip
python scripts/compress_keep_sh.py input.ply output_dir/ scene_name
```

## Scripts

| Script | Description |
|--------|-------------|
| **`compress.py`** | **One-step compression: input PLY → optimized output PLY** |
| `compress_stages.py` | Multi-stage compression with all intermediate outputs |
| `downsample_gs.py` | Importance-based Gaussian downsampling at various ratios |
| `convert_splat.py` | Convert PLY to .splat format for web viewers |
| `compress_keep_sh.py` | SH-preserving compression with Morton sort, f16/i16/mixed quantization |
| `export_lightning_ply.py` | Export PLY from Lightning checkpoint |

## 3DGS PLY Structure

In this pipeline’s SH3 float32 PLY layout, each Gaussian occupies **236 bytes**.

| Property | Count | Size | Share |
|----------|-------|------|-------|
| xyz (position) | 3 × f32 | 12B | 5% |
| f_dc (SH DC color) | 3 × f32 | 12B | 5% |
| f_rest (SH higher order) | 45 × f32 | 180B | **76%** |
| opacity | 1 × f32 | 4B | 2% |
| scale | 3 × f32 | 12B | 5% |
| rotation | 4 × f32 | 16B | 7% |

SH higher-order terms (`f_rest`) dominate file size — reducing SH degree is the most effective compression.

## Compression Techniques

### Pruning
The pipeline keeps points where `sigmoid(opacity) > 0.005` by default. Check thin structures and low-opacity regions before using a more aggressive threshold.

### SH Degree Reduction
| SH Degree | Meaning | f_rest count | Bytes/Gaussian |
|-----------|---------|-------------|----------------|
| 3 (default) | Full view-dependent color | 45 | 236 |
| 1 | Approximate directionality | 9 | 92 |
| 0 (DC only) | Same color from all angles | 0 | 56 |

### Importance-Based Downsampling
```
importance = sigmoid(opacity) × volume
volume = exp(scale_x) × exp(scale_y) × exp(scale_z)
```
Keep the top-K most important Gaussians. Large, opaque Gaussians are preserved; small, transparent ones are removed.

### Data Type Reduction

These storage estimates describe the packed formats in `scripts/compress_keep_sh.py`.

| Method | Description | Savings |
|--------|-------------|---------|
| float16 | All values as half-precision | 50% |
| int16 quantized | xyz f32, rest int16 per-column | ~45% |
| mixed (recommended) | xyz f32 + f_dc f16 + f_rest uint8 + rest f16 | ~65% |

### Morton Code Sorting
Morton sorting places nearby Gaussians next to each other before gzip compression. Measure the resulting file size on each scene.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
