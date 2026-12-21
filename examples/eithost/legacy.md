# Classic 3,806-cell control

[中文](legacy.zh-CN.md) · [Measured workflow on the 2,650-cell mesh](README.md)

This is an independent, static control. Each plane uses 208 reference magnitudes, 208 target magnitudes and 208 channel weights from the same cycle. Two weighted NOSER inversions use the classic complete electrode model mesh. Universal Kriging estimates the interior display slices. For the measured 2,650-cell case and its temporal history, use the measured workflow above.

## Reconstruct cycle 549

From the extracted project root, use one of these commands. Leave out the measured-profile flag.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1
```

```bash
bash examples/eithost/run.sh
```

For a local CPU environment use the following commands.

```bash
bash scripts/install-eithost.sh cpu
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/eithost/reproduce.py --output results/eithost-1.5
```

Open `results/eithost-1.5/index.html` and `report.json`. The optional reference arrays are read after both solves and interpolation. No stored image enters the calculation. The zero-input control should have zero maximum change. The two acquisitions are 164.0082 ms apart. This baseline uses a different mesh and temporal convention than the measured workflow. Do not compare their cells by position in the arrays.

## Other archived inputs

Read a matching Data directory containing the original runs.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -ArchiveData D:\EIT\Data -OutputDirectory .\results\from-archive
```

```bash
OUTPUT_DIR=results/from-archive bash examples/eithost/run.sh --archive /path/to/Data
```

Supply one input for a single-plane comparison.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -ArchiveData .\examples\eithost\case -Single lower.h5 -Block 549 -OutputDirectory .\results\one-plane
```

```bash
OUTPUT_DIR=results/one-plane bash examples/eithost/run.sh --archive examples/eithost/case --single lower.h5 --block 549
```

Supply another matched pair and identify the desired cycle.

```bash
OUTPUT_DIR=results/another-pair bash examples/eithost/run.sh --archive /path/to/Data \
  --lower runs/.../derived/derived_shard_000000.h5 \
  --upper runs/.../derived/derived_shard_000000.h5 --block 549
```

Use the generated HDF5 files for numerical checks. Keep the XDMF and volume HDF5 together for visualization. Intermediate layers are interpolation estimates without cross-plane voltage measurements.

## References

The source measurements are excerpts of [Mendeley Data version 2](https://doi.org/10.17632/jpmshx9kkh.2). The comparison uses the [public solver](https://github.com/CBZ199671/PyEIDORS/tree/dde7124e8500223e919e5ba27f8bee205a522d3db) on its 3,806-cell mesh. See the [EitHost license](case/EitHost-LICENSE.txt) and [PyEIDORS license](../../LICENSE).
