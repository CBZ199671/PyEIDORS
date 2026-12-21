# PyEIDORS 1.5 Python and JSON API

[中文](API.zh-CN.md) · [Manual](manual.html#api) · [EitHost settings](eithost-1.5.md) · [Worker protocol](compatibility.md)

## Choose an environment

Run commands from the extracted folder containing `pyeidors.backend.json`. The standalone API requires no EitHost, WSL, Docker or GPU.

| Environment | First action |
|---|---|
| Windows portable | Run `.\runtime\win64\python.exe -B .\examples\api\demo.py` in PowerShell. The interpreter is isolated from system Python. |
| Existing Python 3.10–3.12 project | In a virtual environment, use `python -m pip install ./sdk/pyeidors-1.5.0-py3-none-any.whl` or `uv pip install ./sdk/pyeidors-1.5.0-py3-none-any.whl`. |
| Standalone wheel | Substitute its actual path. The wheel includes meshes. Obtain scripts and measured data from the project or a release ZIP. |
| Git checkout | In the project's environment use `uv pip install -e .` or `python -m pip install -e .`. |

The tested combination is Python 3.11.14, NumPy 1.26.4, SciPy 1.12.0 and h5py 3.11.0. Installing the wheel requires a source for its dependencies. Windows portable packages work offline. Classic FEniCS, PyTorch and CUQIpy workflows still require their own developer environment. Plotting, spreadsheet and YAML packages are in the optional `classic` extra.

## Run all examples

Choose **PyEIDORS.exe → API demos → View result** or double-click `Run-Demos.cmd` on Windows. In a checkout with the SDK installed, run `python examples/api/demo.py --open`. The demos read only bundled inputs, independent of any Data folder previously selected in the launcher.

Each run creates `results/demo-<timestamp>/`. Use `--output` with a new folder to control the destination. Successful runs write a bilingual offline `index.html`, an interactive volume section, `summary.json` and the following files under the run's `results/` folder. Check the exit code and terminal log if no report appears.

| Example | What to change | Output |
|---|---|---|
| [measurements.py](../examples/api/measurements.py) | Reference, target, quality weights or history | `api-measurements/layers.h5`. The archive check uses an absolute tolerance of 1e-9. |
| [stream.py](../examples/api/stream.py) | Frame-by-frame updates and reset behavior | `api-stream/last.h5`. Six streamed updates must match a batch. |
| [simulated_2d.py](../examples/api/simulated_2d.py) | Target position and contrast | `api-synthetic/lower.json` with 208 channels |
| [volume_3d.py](../examples/api/volume_3d.py) | The volume, twin-ring electrodes and regularization | `api-3d/model.npz`, `reconstruction.h5`, `reconstruction.vtu` |
| [demo.py](../examples/api/demo.py) | Process control, failure handling and JSON on stdin | `api-cli.h5` and the combined report |

To run individual examples use the commands below. They reuse filenames under `results/api-*`. Keep separate folders for comparisons.

```bash
python examples/api/simulated_2d.py
python examples/api/measurements.py --verify
python examples/api/volume_3d.py
```

## From voltages to images

```python
from pyeidors.api import Solver2D, reconstruct_pseudo3d

solver = Solver2D()
lower = solver.reconstruct(ref_lower, target_lower, weights=w_lower)
upper = solver.reconstruct(ref_upper, target_upper, weights=w_upper)
volume = reconstruct_pseudo3d(lower, upper, layers=5)

print(lower.change.shape, volume.values.shape)
lower.save("out/lower.svg")
volume.save("out/planes.h5")
volume.save("out/display.vtu")
```

Supply your own `ref_*`, `target_*` and `w_*` arrays. Omit `weights` if unavailable. Use the simulated example above for ready-to-run inputs.

| Entry point | Input | Result |
|---|---|---|
| `Solver2D.forward` or `forward_2d` | A background scalar or conductivity per triangle | 208 voltages |
| `Solver2D.jacobian` | Unit background, optional `contact=True` | 208 × cells or 208 × 16 sensitivity matrix |
| `Solver2D.reconstruct` or `reconstruct_2d` | Reference and target, optional weights | One `Image` |
| `Solver2D.iter_sequence` | Reference, sequence, optional cycle numbers and weights | An `Image` for each frame |
| `Solver2D.reconstruct_sequence` | Same as above | Final filtered `Image` |
| `reconstruct_pseudo3d` | Two real images on the same mesh | `LayeredImage` with planes, heights and relative variance |
| `interpolate_pseudo3d` | Nodes, triangles and two real cell fields | `LayeredImage` |
| `Solver3D.forward` and `Solver3D.jacobian` | Volume and signed measurement protocol | Voltages and volume sensitivity |
| `Solver3D.reconstruct` or `reconstruct_3d` | Volume model, real reference and target voltages | An `Image` on tetrahedra |

### 2D inputs

- **Order.** There are 16 adjacent drives and 13 adjacent voltage pairs per drive after excluding current electrodes. Pass `(208,)` or row-major `(16, 13)`. Inspect `solver.channels`, whose zero-based rows are `[I+, I−, V+, V−]` starting with `[1, 0, 2, 3]`. Map wiring and polarity first. The solver expects demodulated, gain-corrected voltages for unit drive and an appropriate reference. Raw ADC samples need preprocessing.
- **Mesh.** The default `mesh="eithost"` uses size 0.08, 1,398 nodes and 2,650 triangles on a normalized disk. `mesh="v1"` defaults to 3,806 cells and supports a configurable `mesh_size`. Display nodes use unit radius. Conductivity is relative to a unit background.
- **Input type.** Use `mode="amplitude"` for precomputed magnitudes, `"signed"` for signed real components or `"complex"` for phasors with `precision="complex64"` or `"complex128"`. Real paths reject complex inputs. Weights range from 0 to 1. Zero excludes a channel. Keep at least one positive weight.
- **Inverse.** Methods are `"noser"`, `"laplace"` and `"curvature"`. The measured NOSER profile uses `alpha=0.01`. The default orientation is target minus reference. Pass `orientation="reference_minus_target"` to reverse it. Simulated `forward` accepts a scalar or 16 contact impedances. The 2D inverse uses the selected model's fixed contacts.
- **Result.** `Image.nodes`, `cells` and `centers` describe the mesh. `conductivity` includes the background, `change` is the difference and `raw_conductivity` precedes temporal filtering. `measured` and `simulated` are measured and linearly predicted voltage differences. See `metadata` for parameters and filter diagnostics.

### Streaming and batches

```python
import h5py
from pyeidors.api import Solver2D, Pseudo3D

solver = Solver2D(alpha=0.01, kalman="fast_image", process_noise=0.05)
images = []
with h5py.File("examples/eithost/case/paper_inputs.h5", "r") as f:
    for label in ("lower", "upper"):
        g = f[label]
        images.append(solver.reconstruct_sequence(
            g["reference"][:], g["target"][:], weights=g["weights"][:],
            blocks=g["block"][:], stream=label,
        ))
display = Pseudo3D()
volume = display.reconstruct(*images, layers=5)
print(volume.values.shape, volume.relative_variance.shape)
```

Single-frame calls are static by default. For streaming use `solver.reconstruct(ref, target, stream="lower", block=116)`. Increase block numbers strictly or omit them for automatic numbering. Change references with `reset=True` or call `solver.reset("lower")`. Each instance supports up to 32 independent streams. Call an instance serially. Give each independent acquisition process its own instance.

Target sequences accept `(F,208)` or `(F,16,13)`. Weights may be fixed or frame-specific. Both sequence methods start a fresh sequence by default. Use `reset=False` for subsequent chunks. Iteration commits each yielded state. A failed `reconstruct_sequence` rolls back the batch. Cycle 549 depends on 434 lower and 405 upper updates. Solving the final frame in isolation loses filter history.

### Pseudo-3D

To interpolate already reconstructed real cell fields, use the following array interface.

```python
import numpy as np
from pyeidors.api import interpolate_pseudo3d

volume = interpolate_pseudo3d(
    lower.nodes, lower.cells, np.stack([lower.change, upper.change]),
    source_z=(-1, 1), display_z=[-1, -0.4, 0.0, 0.5, 1],
    quality=[lower.quality, upper.quality],
)
xyz, tetrahedra, values, variance = volume.as_tetrahedra()
```

- `reconstruct_pseudo3d` uses conductivity by default. Use `field="change"` for differences. The two images must share coordinates, cell ordering, background and input mode. The application must pair times and align geometry. For complex images choose a real component, imaginary component or magnitude explicitly and pass arrays.
- Use the same length scale for `source_z` and the mesh, lower plane first. Set a uniform layer count or provide strictly increasing `display_z` including both endpoints. Defaults are five layers, three neighbors, `spatial_range=2.5` and `axial_range=1.0`. Reuse `Pseudo3D` to cache geometry and weights.
- `values` and `relative_variance` have shape `(layers, cells)`. Endpoints preserve their inputs and have zero interpolation variance. Middle values are estimates without cross-plane observations. `as_tetrahedra()` returns the display volume and values between neighboring planes. HDF5 retains the original planes.

### Interpolation and display

`Pseudo3D()` uses the same stable three-site default as EitHost. `Pseudo3D(neighbors=8)` uses a wider neighborhood with a positive semidefinite geometric embedding. For the historical round 549 comparison, select `Pseudo3D(interpolation_mode="archive")`. It retains the original eight-site graph metric and variance calculation, which can introduce speckles in the interior. Both modes preserve the two inputs exactly. `measurements.py --verify` checks the historical result separately and exports stable fields by default. Add `--archive-kriging` with a distinct output directory to export the historical fields.

In JSON set `interpolation_mode` inside `display` for `pseudo3d` or `options` for `interpolate`. In a worker HDF5 request the optional setting belongs in `config_json`. Output metadata records `interpolation_mode`, `neighborhood_size`, `max_abs_weight` and `guarded_values` (the count clipped to local extrema).

```python
from pyeidors.api import project_cells_to_nodes
nodal = project_cells_to_nodes(volume.nodes, volume.cells, volume.values)
print(nodal.shape, volume.metadata["interpolation_mode"])
```

The function accepts real or complex arrays of shape `(cells,)` or `(planes, cells)` and weights by triangle area or tetrahedron volume. SVG interpolates the resulting nodes continuously. VTU includes a `display_*` field in `PointData`. Use the original HDF5 arrays or VTU `CellData` for quantitative work.

### Volumetric CEM

```python
import numpy as np
from pyeidors.api import Solver3D

s = Solver3D.cylinder(electrodes_per_ring=8)
ref = s.forward()
inclusion = np.linalg.norm(s.centers - [0.48, 0.18, -0.39], axis=1) < 0.32
target = s.forward(1 + 0.1 * inclusion)
image = s.reconstruct(ref, target, alpha=0.01)
image.save("out/reconstruction.vtu")
```

This is an independent synthetic twin-ring experiment with cross-ring drives and measurements. When using a custom layout, supply the actual geometry and channel ordering.

```python
s = Solver3D(nodes, tetrahedra, electrode_faces, electrode_ids, channels,
             contact_impedance=z_contact, current=drive_current, background=sigma0)
result = s.reconstruct(reference, target, weights=channel_weights, alpha=0.01)
```

| Parameter | Convention |
|---|---|
| `nodes`, `tetrahedra` | Coordinates `(N,3)` and zero-based cells `(T,4)` on a connected, non-overlapping volume |
| `electrode_faces`, `electrode_ids` | Exterior triangles `(K,3)` and labels `(K,)` numbered consecutively from 0, one electrode per face |
| `channels` | `(M,4)` rows of `[I+, I−, V+, V−]`. Both signed real voltage vectors have shape `(M,)` in this order. |
| `current`, `contact_impedance` | Positive current and positive scalar or per-electrode contacts. Use consistent m, A, V, Ω·m² and S/m units. |
| `background` | Positive scalar or one positive value per tetrahedron |

The volume solver uses real P1 potentials, piecewise-constant conductivity, the complete electrode model, an adjoint Jacobian and a weighted single-step NOSER difference inverse. The regularization coefficient is `alpha` times the mean diagonal of the measurement-space matrix. Large nonlinear changes, complex contacts and hardware experiments require separate validation. Memory scales primarily with `M × T` and the square of the active channel count. The included measured case supports 2D and pseudo-3D only.

### Export and read

Use `.save("result.h5")` for arrays and metadata, `.save("result.vtu")` for an unstructured grid with separate real and imaginary components, and `.save("result.svg")` for real 2D differences or layered images. Reusing a filename updates the file.

```python
import h5py

with h5py.File("results/api-measurements/layers.h5", "r") as f:
    z = f["display_z"][:]
    values = f["display_layer_values"][:]
    variance = f["relative_variance"][:]
    print(z, values.shape, variance.shape)
```

Run this after `measurements.py` from the package root, or inside the timestamped demo folder. Both SDK image types store `node_coords`, `cell_connectivity` and the attribute `metadata_json`. Single images also store `conductivity`, `raw_conductivity`, `conductivity_change`, `measured` and `simulated`. Native EitHost archives and worker exchange formats have their own schemas.

### JSON from other languages

After running `simulated_2d.py`, submit the generated lower-plane request.

```bash
python -m pyeidors.api --input results/api-synthetic/lower.json --output results/api-synthetic/lower.h5
```

After installing the wheel you may also call `pyeidors-solve`. Without paths the process reads one UTF-8 JSON object from standard input and emits one JSON response on standard output. Close the input stream. Inspect the exit code and standard error on failure.

| kind | Additional fields |
|---|---|
| `2d` | `reference`, `target` or `targets`, optional `weights`, `block` or `blocks`, and `options` for Solver2D |
| `pseudo3d` | `lower` and `upper` each carry 2D inputs. Use `options` for the solver and `display` for interpolation. |
| `interpolate` | `nodes`, `cells`, `values` and optional interpolation `options` |
| `3d` | `model` contains the Solver3D constructor data, followed by `reference`, `target`, optional `weights` and `options.alpha` |

Use this CLI for independent real-valued jobs. For complex phasors, persistent state or streaming use Python objects or the [worker protocol](compatibility.md).
