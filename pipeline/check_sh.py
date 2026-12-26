"""Small CPU interoperability check. Do not use the pipeline's own PLY reader as the oracle."""

import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeline.compress import compress_ply


def check_layout():
    """Write an external-style ASCII PLY and inspect the binary SH1 export."""
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(45)]
    names += [
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    channels = [list(range(start, start + 15)) for start in (101, 201, 301)]
    # IDs make a misplaced term obvious. They are not measured colours.
    row = [
        1,
        2,
        3,
        0.25,
        0.5,
        0.75,
        *channels[0],
        *channels[1],
        *channels[2],
        1,
        -2,
        -2,
        -2,
        1,
        0,
        0,
        0,
    ]
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "channels.ply"
        header = ["ply", "format ascii 1.0", "element vertex 1"]
        header += [f"property float {name}" for name in names]
        source.write_text(
            "\n".join([*header, "end_header", " ".join(map(str, row)), ""]),
            encoding="ascii",
        )
        output = Path(tmp) / "reduced.ply"
        compress_ply(
            source, output, sh_degree=1, float16=False, input_sh_layout="channel-major"
        )
        head, payload = output.read_bytes().split(b"end_header\n", 1)
    lines = head.decode("ascii").splitlines()
    if "element vertex 1" not in lines:
        raise RuntimeError("Expected one retained Gaussian")
    props = [line.split() for line in lines if line.startswith("property ")]
    if len(props) != 23 or any(p[1] != "float" for p in props):
        raise RuntimeError(
            "Expected 23 float32 properties including nine non-DC coefficients"
        )
    if "format binary_little_endian 1.0" in lines:
        order = "<"
    elif "format binary_big_endian 1.0" in lines:
        order = ">"
    else:
        raise RuntimeError("Expected a binary PLY")
    values = dict(zip([p[2] for p in props], struct.unpack(order + "23f", payload)))
    actual = [values[f"f_rest_{i}"] for i in range(9)]
    expected = [101, 102, 103, 201, 202, 203, 301, 302, 303]
    if actual != expected:
        raise RuntimeError(f"Incorrect SH1 layout. Expected {expected}, got {actual}")
    return actual


def main():
    values = check_layout()
    print("SH3 to SH1 | one synthetic Gaussian | coefficient IDs")
    for channel, i in zip(("Red", "Green", "Blue"), (0, 3, 6)):
        print(f"{channel:<6} " + "  ".join(f"{v:.0f}" for v in values[i : i + 3]))
    print("9/9 slots verified. No training, rendering or image-quality score.")


if __name__ == "__main__":
    main()
