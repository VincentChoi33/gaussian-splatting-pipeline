"""Step 5: Compress Gaussian PLY — prune, SH reduction, f16, downsample."""
import logging
from math import isqrt
from numbers import Integral
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from pipeline.metadata import ensure_metadata_dir, write_json_atomic

log = logging.getLogger("pipeline.compress")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


CHANNEL_MAJOR = "channel-major"
COEFFICIENT_MAJOR = "coefficient-major"
LAYOUT_COMMENT = "gaussian_sh_layout "


def degree_from_rest_count(count: int) -> int:
    """Each RGB channel must have the same complete set of non-DC bands."""
    side = isqrt(count // 3 + 1)
    if count != 3 * (side * side - 1):
        raise ValueError(f"Invalid f_rest count {count}. Expected 3 * ((degree + 1)^2 - 1).")
    return side - 1


def _ply_indices(count):
    """File index for each coefficient-major value, in RGB triplet order."""
    per_channel = count // 3
    for k in range(per_channel):
        for color in range(3):
            yield color * per_channel + k


def load_ply(path: Path, *, input_sh_layout=None):
    """Read one PLY into the coefficient-major representation used by reduce_sh."""
    if input_sh_layout not in (None, CHANNEL_MAJOR, COEFFICIENT_MAJOR):
        raise ValueError(f"Unknown input SH layout {input_sh_layout!r}")
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    N = v.count

    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)

    rest_names = {p.name for p in v.properties if p.name.startswith("f_rest_")}
    n_rest = len(rest_names)
    sh_degree = degree_from_rest_count(n_rest)
    if rest_names != {f"f_rest_{i}" for i in range(n_rest)}:
        raise ValueError("Expected consecutive f_rest_0 through f_rest_(N-1) fields")
    if n_rest:
        declarations = {c[len(LAYOUT_COMMENT):] for c in ply.comments if c.startswith(LAYOUT_COMMENT)}
        if not declarations and input_sh_layout is None:
            log.warning(
                "Untagged PLY. Assuming channel-major SH fields. For old packaged exports "
                "select --input-sh-layout coefficient-major."
            )
        input_sh_layout = input_sh_layout or CHANNEL_MAJOR
        if declarations and declarations != {input_sh_layout}:
            raise ValueError("Requested SH layout conflicts with the PLY header")
        indices = _ply_indices(n_rest) if input_sh_layout == CHANNEL_MAJOR else range(n_rest)
        f_rest = np.stack([v[f"f_rest_{i}"] for i in indices], axis=1).astype(np.float32, copy=False)
    else:
        f_rest = np.zeros((N, 0), dtype=np.float32)

    opacity = np.array(v["opacity"], dtype=np.float32)
    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    rots = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)

    return xyz, f_dc, f_rest, opacity, scales, rots, sh_degree


def save_ply(path: Path, xyz, f_dc, f_rest, opacity, scales, rots):
    N = xyz.shape[0]
    if f_rest.ndim != 2 or f_rest.shape[0] != N:
        raise ValueError("Expected one flat coefficient-major f_rest row per Gaussian")
    n_rest = f_rest.shape[1]
    degree_from_rest_count(n_rest)

    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    dtype += [("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4")]
    for i in range(n_rest):
        dtype.append((f"f_rest_{i}", "f4"))
    dtype.append(("opacity", "f4"))
    dtype += [("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4")]
    dtype += [("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4")]

    arr = np.empty(N, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    # Assign the strided columns directly, without a second scene-sized transpose.
    for internal, external in enumerate(_ply_indices(n_rest)):
        arr[f"f_rest_{external}"] = f_rest[:, internal]
    arr["opacity"] = opacity
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = scales[:, 0], scales[:, 1], scales[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = rots[:, 0], rots[:, 1], rots[:, 2], rots[:, 3]

    path.parent.mkdir(parents=True, exist_ok=True)
    comments = [LAYOUT_COMMENT + CHANNEL_MAJOR] if n_rest else []
    PlyData([PlyElement.describe(arr, "vertex")], comments=comments).write(str(path))


def prune(xyz, f_dc, f_rest, opacity, scales, rots, threshold=0.005):
    mask = sigmoid(opacity) > threshold
    return xyz[mask], f_dc[mask], f_rest[mask], opacity[mask], scales[mask], rots[mask]


def reduce_sh(f_rest, current_degree, target_degree):
    """Keep whole RGB triplets from the internal coefficient-major array."""
    if isinstance(target_degree, bool) or not isinstance(target_degree, Integral) or target_degree < 0:
        raise ValueError("sh_degree must be a nonnegative integer")
    if target_degree >= current_degree:
        return f_rest, current_degree
    n_coeffs = (target_degree + 1) ** 2 - 1
    if n_coeffs == 0:
        return np.zeros((f_rest.shape[0], 0), dtype=np.float32), 0
    cur_coeffs = (current_degree + 1) ** 2 - 1
    f_rest = f_rest.reshape(f_rest.shape[0], cur_coeffs, 3)
    return f_rest[:, :n_coeffs, :].reshape(f_rest.shape[0], n_coeffs * 3), target_degree


def validate_downsample_ratio(ratio):
    if ratio is None:
        return None
    if not np.isfinite(ratio) or ratio <= 0 or ratio > 1:
        raise ValueError(f"downsample_ratio must be in (0, 1], got {ratio}")
    return ratio


def quantize_f16(xyz, f_dc, f_rest, opacity, scales, rots):
    """Round values to half precision, retaining interoperable float32 PLY fields."""
    def to16(x):
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = x.astype(np.float16)
        if not np.isfinite(rounded).all():
            raise ValueError(
                "Non-finite value after float16 conversion. Check input coordinates "
                "and disable float16 for data outside the half-precision range."
            )
        return rounded.astype(np.float32)

    return (
        to16(xyz), to16(f_dc),
        to16(f_rest) if f_rest.shape[1] > 0 else f_rest,
        to16(opacity), to16(scales), to16(rots),
    )


def downsample(xyz, f_dc, f_rest, opacity, scales, rots, ratio):
    count = xyz.shape[0]
    if count == 0:
        return xyz, f_dc, f_rest, opacity, scales, rots

    importance = sigmoid(opacity) * np.exp(scales).prod(axis=1)
    k = max(1, int(count * ratio))
    idx = np.argsort(-importance)[:k]
    return xyz[idx], f_dc[idx], f_rest[idx], opacity[idx], scales[idx], rots[idx]


def compress_ply(input_path: Path, output_path: Path, sh_degree=0, float16=True,
                 prune_threshold=0.005, downsample_ratio=None, *, input_sh_layout=None):
    downsample_ratio = validate_downsample_ratio(downsample_ratio)
    if output_path.exists() and output_path.samefile(input_path):
        raise ValueError("Use a separate output path to avoid replacing the input PLY")
    xyz, f_dc, f_rest, opacity, scales, rots, cur_sh = load_ply(
        input_path, input_sh_layout=input_sh_layout
    )
    n_orig = xyz.shape[0]

    xyz, f_dc, f_rest, opacity, scales, rots = prune(
        xyz, f_dc, f_rest, opacity, scales, rots, prune_threshold
    )
    log.info(f"  Pruned: {n_orig:,} → {xyz.shape[0]:,}")

    f_rest, cur_sh = reduce_sh(f_rest, cur_sh, sh_degree)
    log.info(f"  Output SH degree {cur_sh}")

    if downsample_ratio is not None:
        n_before = xyz.shape[0]
        xyz, f_dc, f_rest, opacity, scales, rots = downsample(
            xyz, f_dc, f_rest, opacity, scales, rots, downsample_ratio
        )
        log.info(f"  Downsampled: {n_before:,} → {xyz.shape[0]:,}")

    if float16:
        xyz, f_dc, f_rest, opacity, scales, rots = quantize_f16(
            xyz, f_dc, f_rest, opacity, scales, rots
        )

    save_ply(output_path, xyz, f_dc, f_rest, opacity, scales, rots)
    output_size_bytes = output_path.stat().st_size
    size_mb = output_size_bytes / 1024 / 1024
    log.info(f"  → {output_path} ({xyz.shape[0]:,} GS, {size_mb:.1f} MB)")
    return {
        "path": str(output_path),
        "gaussian_count": int(xyz.shape[0]),
        "ply_scalar_type": "float32",
        "rounded_to_float16": bool(float16),
        "output_size_bytes": int(output_size_bytes),
    }


def run_compress(input_ply: Path, output_dir: Path, cfg: dict, *, input_sh_layout=None):
    sh = cfg.get("sh_degree", 0)
    f16 = cfg.get("float16", True)
    thresh = cfg.get("prune_threshold", 0.005)
    ds = validate_downsample_ratio(cfg.get("downsample", 0.5))
    names = ["compressed.ply"]
    if ds is not None:
        names.append(f"compressed_ds{int(ds * 100)}.ply")
    if any((output_dir / name).exists() and (output_dir / name).samefile(input_ply) for name in names):
        raise ValueError("Use a separate output directory to avoid replacing the input PLY")
    metadata_dir = ensure_metadata_dir(output_dir)

    log.info(f"Compressing {input_ply}")

    output_files = [
        compress_ply(
            input_ply,
            output_dir / "compressed.ply",
            sh_degree=sh,
            float16=f16,
            prune_threshold=thresh,
            input_sh_layout=input_sh_layout,
        )
    ]

    if ds is not None:
        pct = int(ds * 100)
        output_files.append(
            compress_ply(
                input_ply,
                output_dir / f"compressed_ds{pct}.ply",
                sh_degree=sh,
                float16=f16,
                prune_threshold=thresh,
                downsample_ratio=ds,
                input_sh_layout=input_sh_layout,
            )
        )

    compression_report = {
        "input_path": str(input_ply),
        "input_sh_layout": input_sh_layout or CHANNEL_MAJOR,
        "output_sh_layout": CHANNEL_MAJOR,
        "compression_settings": {
            "sh_degree": sh,
            "float16": f16,
            "prune_threshold": thresh,
            "downsample": ds,
        },
        "output_files": output_files,
    }
    write_json_atomic(metadata_dir / "compression_report.json", compression_report)
