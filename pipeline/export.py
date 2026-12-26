"""Step 4: Export full Gaussian PLY from Lightning checkpoint (self-contained)."""
from __future__ import annotations

import logging
import re
from pathlib import Path

import torch

from pipeline.compress import degree_from_rest_count, save_ply
from pipeline.metadata import ensure_metadata_dir, write_json_atomic

log = logging.getLogger("pipeline.export")


def find_best_checkpoint(training_dir: Path, target_step: int | None = None) -> Path:
    """Find checkpoint closest to target step (or latest if None)."""
    ckpt_files = list(training_dir.rglob("*.ckpt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoints in {training_dir}")

    def extract_step(p: Path) -> int:
        m = re.search(r"step=(\d+)", p.name)
        return int(m.group(1)) if m else 0

    if target_step is None:
        return max(ckpt_files, key=extract_step)

    return min(ckpt_files, key=lambda p: abs(extract_step(p) - target_step))


def ckpt_to_ply(ckpt_path: Path, output_path: Path):
    """Extract Gaussian PLY from Lightning checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]

    prefix = "gaussian_model.gaussians."
    means = state[f"{prefix}means"].numpy()
    shs_dc = state[f"{prefix}shs_dc"].numpy()
    shs_rest = state[f"{prefix}shs_rest"].numpy()
    opacities = state[f"{prefix}opacities"].numpy()
    scales = state[f"{prefix}scales"].numpy()
    rotations = state[f"{prefix}rotations"].numpy()

    gaussian_count = means.shape[0]
    if shs_rest.ndim != 3 or shs_rest.shape[0] != gaussian_count or shs_rest.shape[2] != 3:
        raise ValueError("Expected Lightning shs_rest shaped [N, coefficients, 3]")
    n_rest = shs_rest.shape[1] * 3
    sh_degree = degree_from_rest_count(n_rest)
    # The shared writer converts the internal RGB triplets to file order.
    save_ply(
        output_path, means, shs_dc.reshape(gaussian_count, 3),
        shs_rest.reshape(gaussian_count, n_rest), opacities.reshape(gaussian_count),
        scales, rotations,
    )

    output_size_bytes = output_path.stat().st_size
    size_mb = output_size_bytes / 1024 / 1024
    log.info(f"Exported {gaussian_count:,} Gaussians (SH degree {sh_degree}) → {output_path} ({size_mb:.1f} MB)")
    return {
        "gaussian_count": int(gaussian_count),
        "output_path": str(output_path),
        "output_size_bytes": int(output_size_bytes),
    }


def run_export(scene_dir: Path, cfg: dict) -> Path:
    """Find checkpoint and export PLY."""
    training_dir = scene_dir / "training"
    metadata_dir = ensure_metadata_dir(scene_dir)
    target_step = cfg.get("step")
    ckpt = find_best_checkpoint(training_dir, target_step)
    log.info(f"Using checkpoint: {ckpt.name}")

    output_path = scene_dir / "full.ply"
    export_report = {
        "chosen_checkpoint": str(ckpt),
        "target_step": target_step,
        **ckpt_to_ply(ckpt, output_path),
    }
    write_json_atomic(metadata_dir / "export_report.json", export_report)
    return output_path
