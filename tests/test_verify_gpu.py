"""CPU controls for the diagnostics. Only verify_gpu.py on NVIDIA hardware can pass the GPU gate."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pipeline.config import load_config
from scripts import verify_gpu


def test_packaged_and_example_configs_use_pinned_hloc_keys():
    root = Path(__file__).resolve().parents[1]
    for config in (load_config(), load_config(root / "configs/default.yaml")):
        assert config["reconstruct"]["feature"] == "superpoint_max"
        assert config["reconstruct"]["matcher"] == "superpoint+lightglue"


def test_default_gpu_check_never_passes_without_cuda(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        verify_gpu.main([])
    assert exc.value.code == 2
    assert "GPU verification did not run" in capsys.readouterr().err


def test_install_mode_marks_gpu_unverified(monkeypatch, capsys):
    monkeypatch.setattr(verify_gpu, "check_install", lambda: ({}, ()))
    monkeypatch.setattr(
        verify_gpu, "check_gpu", lambda _: pytest.fail("unexpected GPU access")
    )
    verify_gpu.main(["--build-only"])
    assert json.loads(capsys.readouterr().out)["gpu"] == "not run (--build-only)"


@pytest.mark.parametrize(
    "toolkit,torch_cuda",
    [
        ("12.1", "13.4"),
        ("13.4", "12.1"),
        ("12.1", "12.1"),
        ("13.4", None),
        ("invalid", "13.4"),
    ],
)
def test_incompatible_toolchains_fail(toolkit, torch_cuda):
    with pytest.raises(RuntimeError, match="CUDA mismatch"):
        verify_gpu.check_cuda_release(
            f"Cuda compilation tools, release {toolkit}, V0", torch_cuda
        )


def test_compatible_toolchain():
    verify_gpu.check_cuda_release(
        "Cuda compilation tools, release 13.4, V13.4.0", "13.4"
    )


def test_python_fallback_is_not_a_native_extension(monkeypatch):
    fake = SimpleNamespace(__file__="wrapper.py", kernel=lambda: None)
    monkeypatch.setattr(verify_gpu.importlib, "import_module", lambda _: fake)
    with pytest.raises(RuntimeError, match="Missing binary"):
        verify_gpu.check_extension("wrapper", ["kernel"])


def test_render_oracle_rejects_corrupt_synthetic_outputs():
    image = torch.zeros((3, 32, 32))
    image[:, 16, 16] = torch.tensor([0.5, 0.25, 0.125])
    assert verify_gpu.check_pixels(image) == [0.5, 0.25, 0.125]
    for invalid in (
        image[:, 1:],
        torch.zeros_like(image),
        image.roll(8, 1),
        image * float("nan"),
        image * 3,
    ):
        with pytest.raises(RuntimeError):
            verify_gpu.check_pixels(invalid)
    image[1, 16, 16] = 0.21
    with pytest.raises(AssertionError):
        verify_gpu.check_pixels(image)


def test_knn_cpu_reference_has_distinct_corner_and_interior_values():
    points, expected = verify_gpu.knn_fixture(4)
    assert len(points) == len(expected) == 64
    # At the corner the three shortest squared distances are 4, 9, 13.
    assert expected[0].item() == pytest.approx(26 / 3)
    # In the interior both horizontal neighbours contribute.
    assert expected[21].item() == pytest.approx(17 / 3)


def test_binary_without_cuda_code_is_rejected(monkeypatch):
    suffix = verify_gpu.importlib.machinery.EXTENSION_SUFFIXES[0]
    fake = SimpleNamespace(__file__="wrapper" + suffix, kernel=lambda: None)
    monkeypatch.setattr(verify_gpu.importlib, "import_module", lambda _: fake)
    monkeypatch.setattr(
        verify_gpu.subprocess, "check_output", lambda *a, **kw: "no device code"
    )
    with pytest.raises(RuntimeError, match="No compiled GPU code"):
        verify_gpu.check_extension("wrapper", ["kernel"])
