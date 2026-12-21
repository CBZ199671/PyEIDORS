# Reconstruct both measured planes from cycle 549

[中文](README.zh-CN.md) · [Illustrated manual](../../docs/manual.html#results) · [API demos](../../docs/API.md) · [EitHost setup](../../docs/eithost-1.5.md) · [Classic comparison](legacy.md)

This example reconstructs the two 2D fields and five-plane pseudo-3D display associated with Figure 6D. It runs on a CPU without acquisition hardware, EitHost or a second-generation backend.

## Run

In the Windows package open **PyEIDORS.exe → Reconstruct → View result**. Leave the defaults at both planes, cycle 549, five layers and the archive check. The bundled preview provides a quick look before running. A new computation uses measurement arrays.

From the source package root, use Windows PowerShell with Docker Desktop running in Linux containers mode.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -Paper
```

On Linux or WSL2 with Docker, run the following command.

```bash
bash examples/eithost/run.sh --paper
```

For a project-local Python environment without Docker, run these commands.

```bash
bash scripts/install-eithost.sh cpu
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/eithost/reproduce.py --paper --output results/paper-1.5
```

Open the generated `index.html` and `report.json` under `results/paper-1.5`. In the viewer, click **中文** to change language. Change the layer, rotate the stack, switch fields or inspect a cell value.

## Change the range or data source

Keep `-Paper` or `--paper` when appending these options.

| Goal | PowerShell | Bash |
|---|---|---|
| Lower 2D only | `-Plane lower` | `--plane lower` |
| Upper 2D only | `-Plane upper` | `--plane upper` |
| Stop at cycle 500 | `-Block 500` | `--block 500` |
| Skip opening reference arrays | `-NoReference` | `--no-reference` |
| Read the original experiment | `-ArchiveData D:\EIT\Data` | `--archive /path/to/Data` |
| Change display settings | `-Neighbors 3 -Layers 7` | `--neighbors 3 --layers 7` |
| Reproduce the historical eight-site interpolation | `-ArchiveKriging` | `--archive-kriging` |

Use `-OutputDirectory .\results\experiment` in PowerShell or prefix the Bash command with `OUTPUT_DIR=results/experiment`. The original experiment folder must contain `runs`. [case.json](case/case.json) identifies the two runs. For other experiments use EitHost or the [array API](../../docs/API.md). A custom range or layer count does not have the same reference as the five-plane cycle 549 case.

## Understand the comparison

- `case/paper_inputs.h5` holds measured inputs, identity and timing information. Each plane uses its own fixed reference. The filtered result depends on the entire history.
- `eit_meshes/eithost_2650.npz` contains ordered coordinates and triangles. The solver computes its own matrices.
- `case/paper_reference.h5` is used only after solving the requested fields. The comparison uses archived reconstruction and pseudo-3D values. It is independent of the browser's rendering style.

| Cycle 549 | Lower EIT-01 | Upper EIT-02 |
|---|---:|---:|
| Start and update count | 116, 434 | 145, 405 |
| Maximum absolute error before filtering | 2.44 × 10⁻¹⁵ | 2.89 × 10⁻¹⁵ |
| Maximum absolute error after filtering | 2.22 × 10⁻¹⁵ | 2.66 × 10⁻¹⁵ |
| Fit quality score | 0.779401305 | 0.779401305 |

The five planes span z = −1 to 1. Stable three-site Kriging preserves both measured fields and estimates the three interior planes. At z = 0 in round 549, the RMS difference across adjacent triangle edges fell from about 0.005818 to 0.001168. The number of predictions clipped to local extrema fell from 2,487 to zero over all three interior planes. This measures continuity before shading. It does not establish spatial accuracy.

The default reference check covers both 2D fields. Select **Legacy Kriging**, or add `--archive-kriging` to `--paper`, to reproduce the historical five planes. With default heights and layer count, the maximum absolute error was about 1.03 × 10⁻¹³ across 13,250 values and 5.39 × 10⁻¹² for relative variance. This historical mode can reproduce the speckles.

The viewer shades area-weighted node values continuously. Choose **Raw cells** for the piecewise constant field. Hover readings and extrema always use original cells. ParaView can display the continuous `display_delta_sigma` or inspect the underlying cell fields.

| Output | Interpretation |
|---|---|
| `lower.result.h5`, `upper.result.h5` | Last single-plane fields, voltage fits and diagnostics |
| `pseudo3d.request.h5`, `pseudo3d.result.h5` | Reusable interpolation request, display fields and relative variance |
| `volume.xdmf`, `volume.h5` | Keep together. Open XDMF in ParaView for 31,800 display tetrahedra. |
| `index.html`, `report.json` | Interactive viewer and numerical metadata |

## Reuse the solver

For the high-level API use [measurements.py](../api/measurements.py). This lower-level example uses the same reconstruction workflow.

```python
import h5py
import numpy as np
from pyeidors.eithost import Interpolator, Reconstructor

solver = Reconstructor(paper=True)
kriging = Interpolator()
planes = []
with h5py.File("examples/eithost/case/paper_inputs.h5") as data:
    for label in ("lower", "upper"):
        g = data[label]
        ref = g["reference"][:]
        for step, target, w in zip(g["block"][:], g["target"][:], g["weights"][:]):
            frame = solver.reconstruct({
                "reference_frame": {"real": ref},
                "target_frame": {"real": target},
                "metadata": {
                    "set_label": label, "block_number": int(step),
                    "measurement_weights": w, "lambda_eff": 0.01,
                    "dynamic_kalman_enabled": True, "dynamic_kalman_mode": "fast_image",
                    "dynamic_kalman_session_id": label,
                    "dynamic_kalman_fingerprint": "reference-2",
                },
            })
        planes.append(frame.arrays["conductivity"])

# Replace these two example scores with the quality estimates for your frames.
volume = kriging.interpolate(
    frame.arrays["node_coords"], frame.arrays["cell_connectivity"],
    np.stack(planes), [-1, 1], np.linspace(-1, 1, 5), [0.779401305, 0.779401305],
)
print(volume.display_layer_values.shape, volume.relative_variance.shape)
```

## Sources and licenses

The acquisition excerpts come from the [EitHost v2.0.25 data set](https://doi.org/10.17632/jpmshx9kkh.2). The comparison uses [public EitHost](https://github.com/CBZ199671/EitHost/tree/f16d38cc53fd127a49859b3e3adf2f064e61509f) and its published `EcdCwrImageQualityEstimator` coefficients. See the [EitHost license](case/EitHost-LICENSE.txt) and [PyEIDORS license](../../LICENSE). When publishing work, record the DOI, acquisition IDs, parameters and software versions, and cite the [PyEIDORS software paper](https://doi.org/10.1016/j.softx.2026.102704).
