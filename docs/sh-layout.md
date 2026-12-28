# Directional colour in Gaussian PLY files

When a Gaussian has spherical harmonics of degree `d`, each colour has
`K = (d + 1)² − 1` non-constant coefficients. The three DC values live in
`f_dc_0` through `f_dc_2`. The numbered `f_rest_*` fields in the
[Graphdeco reader](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/scene/gaussian_model.py#L259-L266)
and the [Lightning reader](https://github.com/yzslab/gaussian-splatting-lightning/blob/ebc2e44886725a5270ff931fd029de6d541ce694/internal/utils/gaussian_utils.py#L54-L63)
form three contiguous channel blocks. This convention is specific to these
readers. Generic PLY files carry no universal SH layout.

| Representation | Order of the same terms |
| --- | --- |
| Lightning checkpoint and internal array | R1 G1 B1 R2 G2 B2 … RK GK BK |
| Channel-major PLY | R1 R2 … RK G1 G2 … GK B1 B2 … BK |

The [exporter](../pipeline/export.py) accepts a trusted Lightning checkpoint
with `shs_rest` shaped `[N, K, 3]`. Both export and compression now use
the [same writer](../pipeline/compress.py). The reader gathers fields in
numeric order and converts to RGB triplets in memory. Reducing degree
keeps the first bands of each colour. Saving writes the three channel
blocks again. New files containing directional terms carry the comment
`gaussian_sh_layout channel-major`.

## Which input do I have?

- A normal channel-major file needs no option. For untagged input with
  directional terms the CLI logs its assumption unless you specify the
  layout. The default SH0 result has
  no `f_rest_*` fields and is unaffected by the ordering of those values.
- Earlier **packaged** exports flattened RGB triplets directly. For one
  of those untagged files use `--input-sh-layout coefficient-major` with
  `compress`. The older standalone [Lightning script](../scripts/export_lightning_ply.py)
  transposes its tensor already. Its output uses channel blocks.
- If provenance is unknown, inspect the generating code. The two layouts
  have identical shapes. A layout hint cannot recover coefficients that
  were already discarded by an earlier reduction. Start with the full
  export if it is available.

## Convert an earlier packaged SH3 export

Install the package as described in the [CPU guide](../README.md#try-the-cpu-demo-no-datasets-or-gpu).
Use a fresh directory and keep the original. The example preserves degree,
disables rounding and turns off point removal for finite opacity values.

```sh
out=$(mktemp -d)
printf 'compress:\n  sh_degree: 3\n  float16: false\n  prune_threshold: 0\n  downsample: null\n' > "$out/layout.yaml"
gs-pipeline --config "$out/layout.yaml" compress -i earlier-full.ply -o "$out" \
  --input-sh-layout coefficient-major
```

The result is `$out/compressed.ply`. The metadata report records the input
and output conventions. Only the Gaussian fields supported by this pipeline
are written. Arbitrary PLY elements and custom properties are outside this
conversion. A layout declaration contradicting the selected input, gaps in
the numbered fields or incomplete bands cause an error before output is
written. Keep checkpoints restricted to trusted sources.

## Reproduce the check

Run `python -m pipeline.check_sh` in the lightweight environment or
`python -m pytest -q tests/test_sh_layout.py` in the development environment.
Tests cover independent files, two checkpoint rows, SH0–SH3, an empty
retained set, earlier exports, downsampling, invalid inputs and preserving
the source. These checks validate the file fields. No GPU renderer or
historical image-quality benchmark runs here.
