import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from pipeline.train import run_train

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_framework(tmp_path: Path) -> Path:
    framework = tmp_path / "gaussian-splatting-lightning"
    (framework / "configs").mkdir(parents=True)
    (framework / "main.py").write_text("print('train')\n")
    (framework / "configs" / "gsplat_v1.yaml").write_text("trainer:\n  max_steps: 30000\n")
    return framework


@pytest.mark.parametrize(
    ("requested_profile", "expected_resolved_profile"),
    [("quality", "quality"), ("default", "quality")],
)
def test_run_train_writes_training_profile_and_metrics_for_repo_owned_profile(
    tmp_path,
    monkeypatch,
    requested_profile,
    expected_resolved_profile,
):
    scene_dir = tmp_path / requested_profile
    framework = _make_framework(tmp_path)
    calls = []

    def fake_run(cmd, env, cwd, check):
        calls.append({"cmd": cmd, "env": env, "cwd": cwd})
        training_dir = scene_dir / "training"
        training_dir.mkdir(parents=True, exist_ok=True)
        (training_dir / "eval_metrics.json").write_text(
            json.dumps({"psnr": 31.5, "ssim": 0.91, "lpips": 0.08, "best_step": 12000})
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("pipeline.train.subprocess.run", fake_run)

    run_train(
        scene_dir,
        {
            "framework_path": str(framework),
            "profile": requested_profile,
            "max_steps": 12000,
            "lambda_dssim": 0.15,
            "save_iterations": [1000, 12000],
            "phase_overrides": {},
        },
        name="scene",
    )

    metadata_dir = scene_dir / "metadata"
    profile = json.loads((metadata_dir / "training_profile.json").read_text())
    metrics = json.loads((metadata_dir / "training_metrics.json").read_text())

    assert profile["profile"] == requested_profile
    assert profile["resolved_profile"] == expected_resolved_profile
    assert profile["config_name"] == "quality_first/quality.yaml"
    assert profile["max_steps"] == 12000
    assert profile["synced_profile_path"] == str(framework / "configs" / "quality_first" / "quality.yaml")
    assert profile["command"][0:3] == ["python", str(framework / "main.py"), "fit"]
    assert profile["command_choices"]["requested_profile"] == requested_profile
    assert profile["command_choices"]["resolved_profile"] == expected_resolved_profile
    assert profile["command_choices"]["uses_repo_profile"] is True
    assert Path(profile["framework_path"]) == framework

    assert metrics["psnr"] == 31.5
    assert metrics["ssim"] == 0.91
    assert metrics["lpips"] == 0.08
    assert metrics["best_step"] == 12000
    assert metrics["source_artifact"] == str(scene_dir / "training" / "eval_metrics.json")

    synced_profile = framework / "configs" / "quality_first" / "quality.yaml"
    assert synced_profile.exists()
    synced_data = yaml.safe_load(synced_profile.read_text())
    assert synced_data["trainer"]["max_steps"] >= 1

    assert calls[0]["cwd"] == str(framework)
    assert calls[0]["env"]["CUDA_VISIBLE_DEVICES"] == "0"



def test_run_train_writes_null_metrics_when_backend_metrics_are_missing(tmp_path, monkeypatch):
    scene_dir = tmp_path / "scene"
    framework = _make_framework(tmp_path)

    monkeypatch.setattr(
        "pipeline.train.subprocess.run",
        lambda cmd, env, cwd, check: SimpleNamespace(returncode=0),
    )

    run_train(scene_dir, {"framework_path": str(framework), "phase_overrides": {}}, name="scene")

    metrics = json.loads((scene_dir / "metadata" / "training_metrics.json").read_text())

    assert metrics["psnr"] is None
    assert metrics["ssim"] is None
    assert metrics["lpips"] is None
    assert metrics["source_artifact"] is None



def test_run_train_ignores_normalized_metrics_artifact_without_backend_metrics(tmp_path, monkeypatch):
    scene_dir = tmp_path / "scene"
    framework = _make_framework(tmp_path)

    def fake_run(cmd, env, cwd, check):
        training_dir = scene_dir / "training"
        training_dir.mkdir(parents=True, exist_ok=True)
        (training_dir / "training_metrics.json").write_text(
            json.dumps({"psnr": 99.0, "ssim": 0.99, "lpips": 0.01, "best_step": 1})
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("pipeline.train.subprocess.run", fake_run)

    run_train(scene_dir, {"framework_path": str(framework), "phase_overrides": {}}, name="scene")

    metrics = json.loads((scene_dir / "metadata" / "training_metrics.json").read_text())

    assert metrics["psnr"] is None
    assert metrics["ssim"] is None
    assert metrics["lpips"] is None
    assert metrics["best_step"] is None
    assert metrics["source_artifact"] is None



def test_run_train_raises_clear_error_for_missing_config(tmp_path):
    framework = _make_framework(tmp_path)
    scene_dir = tmp_path / "scene"

    with pytest.raises(FileNotFoundError, match="Training config 'missing.yaml' for profile 'custom' was not found"):
        run_train(
            scene_dir,
            {
                "framework_path": str(framework),
                "profile": "custom",
                "config": "missing.yaml",
                "phase_overrides": {},
            },
            name="scene",
        )



def test_run_train_command_changes_for_profile_and_phase_overrides(tmp_path, monkeypatch):
    scene_dir = tmp_path / "scene"
    framework = _make_framework(tmp_path)
    commands = []

    def fake_run(cmd, env, cwd, check):
        commands.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("pipeline.train.subprocess.run", fake_run)

    run_train(
        scene_dir / "default",
        {"framework_path": str(framework), "config": "gsplat_v1.yaml", "phase_overrides": {}},
        name="default-scene",
    )
    run_train(
        scene_dir / "quality",
        {"framework_path": str(framework), "profile": "quality", "phase_overrides": {}},
        name="quality-scene",
    )
    run_train(
        scene_dir / "patched",
        {
            "framework_path": str(framework),
            "config": "gsplat_v1.yaml",
            "phase_overrides": {"geometry": {"max_steps": 5000}},
        },
        name="patched-scene",
    )

    default_config = commands[0][commands[0].index("--config") + 1]
    quality_config = commands[1][commands[1].index("--config") + 1]
    patched_config = commands[2][commands[2].index("--config") + 1]

    assert default_config == str(framework / "configs" / "quality_first" / "quality.yaml")
    assert quality_config == str(framework / "configs" / "quality_first" / "quality.yaml")
    assert patched_config != default_config
    assert Path(patched_config).exists()

    patched_data = yaml.safe_load(Path(patched_config).read_text())
    assert patched_data["pipeline_overrides"]["geometry"]["max_steps"] == 5000


def test_example_quality_profile_matches_packaged_profile():
    from pipeline.train import _REPO_PROFILES

    example = REPO_ROOT / "configs/lightning/quality_first/quality.yaml"
    bundled = _REPO_PROFILES["quality"]["source"]
    assert yaml.safe_load(example.read_text()) == yaml.safe_load(bundled.read_text())


def test_relative_scene_paths_survive_chdir_into_trainer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    framework = _make_framework(tmp_path)
    scene = Path("output/demo")
    (scene / "images").mkdir(parents=True)

    def check_paths(cmd, env, cwd, check):
        workdir = Path(cwd)
        assert workdir.is_absolute()
        assert (workdir / cmd[1]).is_file()
        data = workdir / cmd[cmd.index("--data.path") + 1]
        out = workdir / cmd[cmd.index("--output") + 1]
        assert data == scene.resolve()
        assert (data / "images").is_dir()
        assert out == scene.resolve() / "training"
        assert out.is_dir()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("pipeline.train.subprocess.run", check_paths)
    run_train(scene, {"framework_path": framework.name})


def test_fit_replaces_trainer_save_defaults_once(tmp_path, monkeypatch):
    framework = _make_framework(tmp_path)
    requested = [400, 900]

    def check_schedule(cmd, env, cwd, check):
        assert cmd.count("--save_iterations") == 1
        assert json.loads(cmd[cmd.index("--save_iterations") + 1]) == requested
        assert not any(part.startswith("--save_iterations+=") for part in cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("pipeline.train.subprocess.run", check_schedule)
    run_train(tmp_path / "scene", {"framework_path": str(framework), "save_iterations": requested})


def test_default_profile_selects_the_pinned_gsplat_renderer():
    from pipeline.train import _REPO_PROFILES

    config = yaml.safe_load(_REPO_PROFILES["quality"]["source"].read_text())
    assert "pipeline" not in config
    assert config["model"]["renderer"] == "internal.renderers.gsplat_v1_renderer.GSplatV1Renderer"


def test_train_propagates_backend_failure_without_writing_success_metrics(tmp_path, monkeypatch):
    framework = _make_framework(tmp_path)
    scene = tmp_path / "scene"

    def fail(cmd, env, cwd, check):
        assert check is False
        return SimpleNamespace(returncode=4)

    monkeypatch.setattr("pipeline.train.subprocess.run", fail)
    with pytest.raises(RuntimeError, match="Training failed with exit code 4"):
        run_train(scene, {"framework_path": str(framework)})
    assert not (scene / "metadata/training_metrics.json").exists()
