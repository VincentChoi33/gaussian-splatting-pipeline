"""Physical field checks. Expected values never pass through the pipeline reader."""

import json

import numpy as np
import pytest
import torch
from pipeline.cli import main
from pipeline.compress import compress_ply, run_compress
from pipeline.export import ckpt_to_ply
from plyfile import PlyData, PlyElement


def external(path, ids, *, names=None, opacity=2.0, big_endian=False):
    """An independently constructed single-vertex file. Reverse the header order too."""
    names = names or [f"f_rest_{j}" for j in range(len(ids))]
    fields = dict(zip(names, ids))
    fields.update(
        x=1,
        y=-2,
        z=3,
        f_dc_0=0.25,
        f_dc_1=0.5,
        f_dc_2=0.75,
        opacity=opacity,
        scale_0=-1,
        scale_1=-2,
        scale_2=-3,
        rot_0=1,
        rot_1=0,
        rot_2=0,
        rot_3=0,
    )
    row = np.zeros(1, dtype=[(name, "f4") for name in reversed(fields)])
    for name, value in fields.items():
        row[name] = value
    PlyData(
        [PlyElement.describe(row, "vertex")], byte_order=">" if big_endian else "<"
    ).write(path)
    return path


def read_fields(path):
    ply = PlyData.read(path)
    vertex = ply["vertex"]
    fields = sorted(
        (p.name for p in vertex.properties if p.name.startswith("f_rest_")),
        key=lambda name: int(name[7:]),
    )
    return [vertex[name].tolist() for name in fields]


def channels(k):
    return [100 * color + i for color in (1, 2, 3) for i in range(1, k + 1)]


@pytest.mark.parametrize("degree,retained", [(0, 0), (1, 3), (2, 8), (3, 15)])
def test_external_sh3_preserves_each_channel_prefix(tmp_path, degree, retained):
    source = external(tmp_path / "input.ply", channels(15), big_endian=True)
    path = tmp_path / "output.ply"
    compress_ply(source, path, sh_degree=degree, float16=False)
    assert read_fields(path) == [[x] for x in channels(retained)]
    row = PlyData.read(path)["vertex"]
    assert [row[key][0] for key in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2")] == [
        1,
        -2,
        3,
        0.25,
        0.5,
        0.75,
    ]


def test_two_checkpoint_rows_are_grouped_by_channel_on_disk(tmp_path):
    values = torch.tensor(
        [
            [[101 + i, 201 + i, 301 + i] for i in range(15)],
            [[401 + i, 501 + i, 601 + i] for i in range(15)],
        ],
        dtype=torch.float32,
    )
    state = {
        "means": torch.zeros(2, 3),
        "shs_dc": torch.zeros(2, 1, 3),
        "shs_rest": values,
        "opacities": torch.ones(2, 1),
        "scales": torch.zeros(2, 3),
        "rotations": torch.tensor([[1.0, 0, 0, 0]] * 2),
    }
    ckpt = tmp_path / "local.ckpt"
    torch.save(
        {
            "state_dict": {
                "gaussian_model.gaussians." + key: v for key, v in state.items()
            }
        },
        ckpt,
    )
    path = tmp_path / "full.ply"
    ckpt_to_ply(ckpt, path)
    assert read_fields(path) == [[x, x + 300] for x in channels(15)]
    run_compress(path, tmp_path, {"sh_degree": 2, "downsample": 0.5, "float16": True})
    assert read_fields(tmp_path / "compressed.ply") == [
        [x, x + 300] for x in channels(8)
    ]
    sampled = read_fields(tmp_path / "compressed_ds50.ply")
    assert sampled in ([[x] for x in channels(8)], [[x + 300] for x in channels(8)])


def test_legacy_flattening_requires_an_explicit_hint(tmp_path):
    old = [value for j in range(15) for value in (101 + j, 201 + j, 301 + j)]
    source = external(tmp_path / "old.ply", old)
    before = source.read_bytes()
    config = tmp_path / "options.yml"
    config.write_text(
        "compress:\n  sh_degree: 1\n  downsample: null\n", encoding="utf-8"
    )
    main(
        [
            "--config",
            str(config),
            "compress",
            "-i",
            str(source),
            "-o",
            str(tmp_path),
            "--input-sh-layout",
            "coefficient-major",
        ]
    )
    output = tmp_path / "compressed.ply"
    assert read_fields(output) == [[x] for x in channels(3)]
    assert source.read_bytes() == before
    report = json.loads((tmp_path / "metadata/compression_report.json").read_text())
    assert (report["input_sh_layout"], report["output_sh_layout"]) == (
        "coefficient-major",
        "channel-major",
    )
    with pytest.raises(ValueError, match="conflicts"):
        compress_ply(
            output,
            tmp_path / "new.ply",
            sh_degree=1,
            input_sh_layout="coefficient-major",
        )
    assert not (tmp_path / "new.ply").exists()


@pytest.mark.parametrize("broken", ["incomplete", "gap", "negative", "fraction"])
def test_rejects_incomplete_or_invalid_bands_before_write(tmp_path, broken):
    count = 44 if broken == "incomplete" else 45
    names = [f"f_rest_{i}" for i in range(count)]
    if broken == "gap":
        names[-1] = "f_rest_45"
    source = external(tmp_path / "invalid.ply", list(range(count)), names=names)
    target = tmp_path / "compressed.ply"
    target.write_bytes(b"keep previous output")
    degree = {"negative": -1, "fraction": 1.5}.get(broken, 0)
    with pytest.raises(ValueError, match="f_rest|sh_degree"):
        run_compress(source, tmp_path, {"sh_degree": degree})
    assert target.read_bytes() == b"keep previous output"
    assert not (tmp_path / "compressed_ds50.ply").exists()
    assert not (tmp_path / "metadata/compression_report.json").exists()


def test_alias_of_downsampled_output_cannot_overwrite_source(tmp_path):
    source = external(tmp_path / "compressed_ds50.ply", channels(3))
    before = source.read_bytes()
    with pytest.raises(ValueError, match="separate output"):
        run_compress(source, tmp_path, {"sh_degree": 1})
    assert source.read_bytes() == before and not (tmp_path / "compressed.ply").exists()


def test_empty_survivors_keep_requested_schema(tmp_path):
    source = external(tmp_path / "all_pruned.ply", channels(15), opacity=-15)
    target = tmp_path / "empty.ply"
    compress_ply(source, target, sh_degree=1)
    assert read_fields(target) == [[] for _ in range(9)]


def test_small_probe_works_at_cli_and_rejects_config(tmp_path, capsys):
    assert main(["check-sh"]) is None
    assert "9/9 slots verified" in capsys.readouterr().out
    with pytest.raises(SystemExit) as problem:
        main(["--config", str(tmp_path / "ignored.yaml"), "check-sh"])
    assert problem.value.code == 2


def test_untagged_assumption_is_visible_and_explicit_choice_is_quiet(tmp_path, caplog):
    source = external(tmp_path / "plain.ply", channels(15))
    output = tmp_path / "standard.ply"
    compress_ply(source, output, sh_degree=1)
    assert "Assuming channel-major" in caplog.text
    caplog.clear()
    compress_ply(source, output, sh_degree=1, input_sh_layout="channel-major")
    assert "Assuming channel-major" not in caplog.text


def test_single_file_conversion_rejects_an_input_alias(tmp_path):
    source = external(tmp_path / "same.ply", channels(15))
    before = source.read_bytes()
    with pytest.raises(ValueError, match="separate output"):
        compress_ply(source, source, sh_degree=0)
    assert source.read_bytes() == before
