"""Offline checks for the pinned Linux CUDA stack. A GPU is required by default."""

from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import json
import math
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

EXPECTED = {
    "torch": "2.15.0+cu134",
    "torchvision": "0.29.2+cu134",
    "cuda-toolkit": "13.4.1.0",
    "lightning": "2.5.6",
    "pycolmap": "3.13.0",
    "gsplat": "1.4.0",
}
EXTENSIONS = {
    "simple_knn._C": ("distCUDA2",),
    "diff_gaussian_rasterization._C": (
        "rasterize_gaussians",
        "rasterize_gaussians_backward",
    ),
    "gsplat.csrc": (
        "fully_fused_projection_fwd",
        "fully_fused_projection_bwd",
        "isect_tiles",
    ),
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_cuda_release(nvcc, pytorch):
    match = re.search(r"release (\d+\.\d+),", nvcc)
    require(
        match and match[1] == pytorch == "13.4",
        f"CUDA mismatch: {nvcc!r}, torch {pytorch}",
    )


def check_extension(name, symbols):
    module = importlib.import_module(name)
    path = getattr(module, "__file__", "") or ""
    require(
        path.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)),
        f"Missing binary for {name}",
    )
    for symbol in symbols:
        require(callable(getattr(module, symbol, None)), f"Missing {name}.{symbol}")
    fatbin = subprocess.check_output(["cuobjdump", "--list-elf", path], text=True)
    targets = sorted(set(re.findall(r"sm_[0-9]+[a-z]?", fatbin)))
    require(targets, f"No compiled GPU code for {name}")
    return {"library": Path(path).name, "targets": targets}


def check_nms(device):
    from torchvision.ops import nms

    boxes = torch.tensor(
        [[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 4.0, 4.0], [8.0, 8.0, 9.0, 9.0]],
        device=device,
    )
    scores = torch.tensor([0.9, 0.7, 0.6], device=device)
    keep = nms(boxes, scores, 0.5)
    require(
        keep.device.type == device and keep.tolist() == [0, 2],
        f"Bad torchvision NMS on {device}",
    )


def make_scene(device):
    from internal.cameras.cameras import Cameras
    from internal.models.vanilla_gaussian import VanillaGaussian

    camera = Cameras(
        R=torch.eye(3)[None],
        T=torch.zeros(1, 3),
        fx=torch.tensor([24.0]),
        fy=torch.tensor([24.0]),
        cx=torch.tensor([16.0]),
        cy=torch.tensor([16.0]),
        width=torch.tensor([32], dtype=torch.int32),
        height=torch.tensor([32], dtype=torch.int32),
        appearance_id=torch.zeros(1, dtype=torch.long),
        normalized_appearance_id=torch.zeros(1),
        distortion_params=None,
        camera_type=torch.zeros(1, dtype=torch.int32),
    )[0].to_device(device)
    cloud = VanillaGaussian(sh_degree=1).instantiate()
    cloud.setup_from_number(1)
    cloud.to(device)
    with torch.no_grad():
        params = cloud.gaussians
        params["means"][0] = torch.tensor([0.04, 0.01, 2.0], device=device)
        params["rotations"][0, 0] = 1.0
        params["scales"].fill_(math.log(0.15))
        params["opacities"].fill_(math.log(4.0))
        rgb = torch.tensor([0.8, 0.4, 0.2], device=device)
        params["shs_dc"][0, 0] = (rgb - 0.5) / 0.28209479177387814
    return camera, cloud


def check_projection():
    import numpy as np
    import pycolmap

    camera = pycolmap.Camera(
        model="PINHOLE", width=32, height=32, params=[24.0, 24.0, 16.0, 16.0]
    )
    points = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, -1.0, 3.0]])
    pixels = camera.img_from_cam(points)
    np.testing.assert_allclose(
        pixels, [[16.0, 16.0], [28.0, 16.0], [16.0, 8.0]], rtol=0, atol=1e-6
    )
    return pixels.tolist()


def check_trainer(framework, train):
    """Parse the actual default fit command without starting a trainer or loading weights."""
    import yaml

    from pipeline.train import _REPO_PROFILES, _fit_command

    with TemporaryDirectory() as tmp:
        command = _fit_command(
            framework,
            _REPO_PROFILES["quality"]["source"],
            Path(tmp),
            "probe",
            max_steps=train["max_steps"],
            lambda_dssim=train["lambda_dssim"],
            save_iters=train["save_iterations"],
        )
        raw = subprocess.check_output(
            [*command, "--print_config"], cwd=framework, text=True
        )
    config = yaml.safe_load(raw)
    renderer = config["model"]["renderer"]["class_path"]
    require(
        renderer == "internal.renderers.gsplat_v1_renderer.GSplatV1Renderer",
        "Unexpected renderer",
    )
    require(
        config["save_iterations"] == train["save_iterations"],
        "Changed checkpoint schedule",
    )
    require(config["max_steps"] == train["max_steps"], "Changed step count")
    require(
        config["model"]["metric"]["init_args"]["lambda_dssim"] == train["lambda_dssim"],
        "Changed DSSIM weight",
    )
    return {
        "renderer": renderer,
        "save_iterations": config["save_iterations"],
        "max_steps": config["max_steps"],
        "training": "not run",
    }


def check_install():
    from pipeline.config import load_config
    from pipeline.train import find_framework

    versions = {name: version(name) for name in EXPECTED}
    require(versions == EXPECTED, f"Unexpected package versions: {versions}")
    nvcc = subprocess.check_output(["nvcc", "--version"], text=True)
    check_cuda_release(nvcc, torch.version.cuda)
    check_nms("cpu")
    libraries = {
        name: check_extension(name, symbols) for name, symbols in EXTENSIONS.items()
    }

    # Import the actual front ends but never instantiate networks or fetch weights.
    from hloc import extract_features, match_features, reconstruction
    from hloc.extractors.superpoint import SuperPoint
    from hloc.matchers.lightglue import LightGlue

    defaults = load_config()["reconstruct"]
    feature, matcher = defaults["feature"], defaults["matcher"]
    require(
        extract_features.confs[feature]["model"]["name"] == "superpoint",
        "Bad feature mapping",
    )
    require(
        match_features.confs[matcher]["model"]["name"] == "lightglue",
        "Bad matcher mapping",
    )
    require(
        all(map(callable, (SuperPoint, LightGlue, reconstruction.main))),
        "HLoc API mismatch",
    )

    framework = find_framework()
    training = check_trainer(framework, load_config()["train"])
    sys.path.insert(0, str(framework))
    from internal.entrypoints.gspl import cli
    from internal.renderers.gsplat_v1_renderer import GSplatV1Renderer
    from internal.renderers.vanilla_renderer import VanillaRenderer

    require(callable(cli), "Lightning CLI is missing")
    camera, cloud = make_scene("cpu")
    require(cloud.n_gaussians == 1 and int(camera.width) == 32, "Broken scene fixture")
    renderers = (GSplatV1Renderer().instantiate(), VanillaRenderer())
    return {
        "packages": versions,
        "cuda": torch.version.cuda,
        "native": libraries,
        "hloc": [feature, matcher],
        "fit_arguments": training,
        "cpu_nms": "passed",
        "projected_pixels": check_projection(),
    }, renderers


def check_pixels(image):
    require(tuple(image.shape) == (3, 32, 32), "Unexpected raster dimensions")
    require(
        torch.isfinite(image).all() and image.min() >= 0 and image.max() <= 1,
        "Invalid pixel",
    )
    totals = image.detach().sum((1, 2))
    require(totals[0] > 0 and image[0, 16, 16] > 0.25, "Missing central Gaussian")
    # With one Gaussian on black, opacity and coverage scale all three channels equally.
    torch.testing.assert_close(
        totals / totals[0], image.new_tensor([1.0, 0.5, 0.25]), rtol=1e-3, atol=1e-4
    )
    return totals.tolist()


def knn_fixture(side=12):
    # Separate axis spacings distinguish squared distances from distances.
    # The default exceeds the extension's 1,024-point box size.
    axis = torch.arange(side, dtype=torch.float32)
    points = torch.cartesian_prod(2 * axis, 3 * axis, 5 * axis).contiguous()
    expected = []
    for batch in points.split(64):
        squared = (batch[:, None, :] - points).square().sum(dim=-1)
        nearest = squared.topk(4, largest=False, sorted=True).values
        expected.append(nearest[:, 1:].mean(dim=1))  # exclude self
    return points, torch.cat(expected)


def check_gpu(renderers):
    from simple_knn._C import distCUDA2

    check_nms("cuda")
    grid, expected = knn_fixture()
    distances = distCUDA2(grid.cuda())
    require(
        distances.is_cuda and distances.shape == expected.shape, "Unexpected KNN output"
    )
    torch.testing.assert_close(distances.cpu(), expected, rtol=0, atol=1e-5)
    results = {}
    for renderer in renderers:
        camera, cloud = make_scene("cuda")
        out = renderer.cuda()(camera, cloud, torch.zeros(3, device="cuda"))
        image = out["render"]
        require(
            image.is_cuda and out["visibility_filter"].all(),
            "Gaussian invisible or CPU fallback",
        )
        totals = check_pixels(image)
        image.sum().backward()
        torch.cuda.synchronize()
        gradients = {}
        for key in ("opacities", "shs_dc", "scales"):
            grad = cloud.gaussians[key].grad
            require(
                grad is not None
                and grad.is_cuda
                and torch.isfinite(grad).all()
                and grad.abs().sum() > 0,
                f"Invalid {key} gradient",
            )
            gradients[key] = grad.abs().sum().item()
        results[type(renderer).__name__] = {
            "rgb_sums": totals,
            "gradient_l1": gradients,
        }
    return {
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "knn_points": len(grid),
        "knn_max_error": (distances.cpu() - expected).abs().max().item(),
        "cuda_nms": "passed",
        "renderers": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Check installation without running CUDA kernels",
    )
    args = parser.parse_args(argv)
    if not args.build_only and not torch.cuda.is_available():
        parser.exit(2, "CUDA device unavailable. GPU verification did not run.\n")
    report, renderers = check_install()
    report["gpu"] = (
        "not run (--build-only)" if args.build_only else check_gpu(renderers)
    )
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
