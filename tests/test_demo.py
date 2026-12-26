import json
import numpy as np
import pytest
from plyfile import PlyData

from pipeline.cli import main
from pipeline.demo import run_demo


def _read(path):
    return json.loads(path.read_text())


def test_demo_runs_actual_cpu_stages(tmp_path):
    output = tmp_path / "demo"
    # main() is also the installed console entry point: success must be None.
    assert main(["demo", "--output", str(output)]) is None
    metrics = _read(output / "report" / "metrics.json")
    trace = _read(output / "report" / "decision_trace.json")
    manifest = _read(output / "report" / "demo_manifest.json")
    assert metrics["capture"]["image_count"] == 4
    assert metrics["selection"]["selected_count"] == 4
    assert "reconstruction" not in metrics
    assert "training" not in metrics
    assert "export" not in metrics
    assert trace["artifacts"] == {
        "full_ply": True,
        "compressed_ply": True,
        "downsampled_ply": True,
        "sparse_model": False,
    }
    assert manifest["independent_ply_fixture"] is True
    assert manifest["quality_metrics"] is None
    assert manifest["not_executed_stages"] == ["reconstruct", "train", "export", "render"]
    counts = [64, 56, 28]
    paths = [output / name for name in ("full.ply", "compressed.ply", "compressed_ds50.ply")]
    for path, count in zip(paths, counts):
        vertices = PlyData.read(str(path))["vertex"]
        assert vertices.count == count
        assert np.isfinite(vertices["x"]).all()
    assert paths[2].stat().st_size < paths[1].stat().st_size < paths[0].stat().st_size
    assert manifest["input_size_bytes"] == paths[0].stat().st_size
    for entry, path in zip(manifest["output_files"], paths[1:]):
        assert entry["path"] == path.name
        assert entry["output_size_bytes"] == path.stat().st_size
        assert entry["ply_scalar_type"] == "float32"
        assert entry["rounded_to_float16"] is True


def test_demo_preserves_nonempty_output(tmp_path):
    protected = tmp_path / "existing.txt"
    protected.write_text("keep")
    with pytest.raises(FileExistsError, match="new or empty"):
        run_demo(tmp_path)
    assert list(tmp_path.iterdir()) == [protected]
    assert protected.read_text() == "keep"


def test_demo_fixture_is_deterministic(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    run_demo(first)
    run_demo(second)
    for name in ("full.ply", "compressed.ply", "compressed_ds50.ply"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert _read(first / "report" / "demo_manifest.json") == _read(second / "report" / "demo_manifest.json")


def test_demo_rejects_custom_config_instead_of_ignoring_it(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--config", "custom.yaml", "demo", "-o", str(tmp_path / "demo")])
    assert exc.value.code == 2
    assert "packaged default config" in capsys.readouterr().err
    assert not (tmp_path / "demo").exists()
