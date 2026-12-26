"""Deterministic CPU smoke demo; exercises real stages, not reconstruction."""
from pathlib import Path

import cv2
import numpy as np

from pipeline.compress import run_compress, save_ply
from pipeline.config import load_config
from pipeline.ingest import run_ingest
from pipeline.metadata import read_optional_json, write_json_atomic
from pipeline.report import run_report
from pipeline.select import run_select


def _write_photos(directory: Path) -> None:
    """Four synthetic patterned images; not calibrated or captured views."""
    directory.mkdir()
    y, x = np.indices((64, 64))
    for index in range(4):
        checker = (((x + index * 3) // 8 + y // 8) % 2) * 160 + 48
        image = np.stack((checker, np.roll(checker, 4, axis=0), 255 - checker), axis=-1)
        if not cv2.imwrite(str(directory / f"view_{index:02d}.png"), image.astype(np.uint8)):
            raise OSError("Could not write synthetic image fixture")


def _write_gaussians(path: Path) -> None:
    """Independent SH3 PLY fixture with known prune and downsample counts."""
    index = np.arange(64, dtype=np.float32)
    xyz = np.stack((index % 8, np.floor(index / 8), index % 3), axis=1) * 0.125
    f_dc = np.stack((index / 64, 0.5 - index / 64, (index % 8) / 8), axis=1)
    f_rest = (index[:, None] + np.arange(45, dtype=np.float32)[None, :]) * 0.001
    # Eight low-opacity points will be pruned; remaining scores are distinct.
    opacity = np.where(index % 8 == 0, -10.0, index / 64).astype(np.float32)
    scales = np.full((len(index), 3), -2, dtype=np.float32)
    rots = np.zeros((len(index), 4), dtype=np.float32)
    rots[:, 0] = 1
    save_ply(path, xyz, f_dc, f_rest, opacity, scales, rots)


def run_demo(output: Path) -> Path:
    """Run CPU stages on generated fixtures and record their exact scope."""
    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use a new or empty demo directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    photos = output / "fixture_photos"
    _write_photos(photos)
    run_ingest(photos, output, cfg["ingest"])
    run_select(output, cfg["select"])
    full = output / "full.ply"
    _write_gaussians(full)
    run_compress(full, output, cfg["compress"])
    report = run_report(output, cfg["report"])
    compression = read_optional_json(output / "metadata" / "compression_report.json")
    write_json_atomic(
        report / "demo_manifest.json",
        {
            "fixture": "synthetic_cpu_demo_v1",
            "executed_stages": ["ingest", "select", "compress", "report"],
            "not_executed_stages": ["reconstruct", "train", "export", "render"],
            "independent_ply_fixture": True,
            "input_gaussian_count": 64,
            "input_size_bytes": full.stat().st_size,
            "output_files": [
                {**entry, "path": Path(entry["path"]).name}
                for entry in compression["output_files"]
            ],
            "quality_metrics": None,
        },
    )
    print(f"Synthetic CPU demo complete: {report / 'summary.md'}")
    print("No reconstruction, training, export, rendering, or image-quality benchmark was run.")
    return report
