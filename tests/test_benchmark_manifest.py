import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "validate_benchmarks.py"
SPEC = importlib.util.spec_from_file_location("validate_benchmarks", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_reported_benchmark_manifest_is_consistent() -> None:
    path = ROOT / "benchmarks" / "results" / "reported_rtx4090.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert MODULE.validate_record(record, path) == []


def test_benchmark_validator_rejects_inconsistent_percentages(tmp_path: Path) -> None:
    record = {
        "schema_version": 1,
        "evidence_status": "reproduced",
        "scenes": [
            {
                "name": "tiny",
                "artifacts": [
                    {"variant": "original", "size_mb": 100, "size_percent": 100},
                    {"variant": "compressed", "size_mb": 25, "size_percent": 80}
                ]
            }
        ]
    }
    errors = MODULE.validate_record(record, tmp_path / "bad.json")
    assert any("sizes imply 25.0%" in error for error in errors)


def test_readme_compares_original_and_both_exports_before_installation():
    record = json.loads((ROOT / "benchmarks/results/reported_rtx4090.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lead = readme.split("## Try the CPU demo", 1)[0]
    for scene in record["scenes"]:
        name = scene["name"]
        assert f"### {name}" in lead
        section = lead.split(f"### {name}", 1)[1].split("### ", 1)[0]
        by_variant = {row["variant"]: row for row in scene["artifacts"]}
        original = by_variant["original"]
        smallest = by_variant["sh0_f16_ds50"]
        for variant in ("original", "sh0_f16", "sh0_f16_ds50"):
            key = f"assets/{name.lower()}_{variant}.jpg"
            assert (ROOT / key).is_file()
            assert key in section
            item = by_variant[variant]
            assert f'{item["size_mb"]} MB · {item["psnr"]:.2f} dB' in section
        savings = 100 * (1 - smallest["size_mb"] / original["size_mb"])
        loss = original["psnr"] - smallest["psnr"]
        assert f"{savings:.1f}% smaller" in section
        assert f"{loss:.2f} dB lower" in section
