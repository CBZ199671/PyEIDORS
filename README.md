# PyEIDORS

[简体中文](README.zh-CN.md) · [Release 1.5 and downloads](https://github.com/CBZ199671/PyEIDORS/releases/tag/v1.5.0) · [Original gallery](#gallery--validation) · [Python API](docs/API.md) · [Classic Docker setup](#quick-start) · [Citation](#citation)

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![FEniCS](https://img.shields.io/badge/Classic-FEniCS-orange)](docs/DOCKER.md)
[![PyTorch](https://img.shields.io/badge/Classic-PyTorch-red)](docs/DOCKER.md)
[![Windows](https://img.shields.io/badge/1.5-Windows%20CPU-222222)](https://github.com/CBZ199671/PyEIDORS/releases/tag/v1.5.0)

**PyEIDORS** is an open-source Python toolkit for electrical impedance tomography (EIT). It models electrode voltages and reconstructs conductivity distributions from simulated and experimental measurements. The original framework combines a FEniCS Complete Electrode Model (CEM) with PyTorch acceleration for EIDORS-style absolute and difference imaging.

## PyEIDORS 1.5 in action

<p align="center">
  <img src="pictures/pyeidors-1.5-round-549.png" alt="Round 549. Lower and upper 2D conductivity changes alongside a five-layer pseudo-3D reconstruction." width="1000" />
</p>

**Round 549.** The lower and upper planes were reconstructed independently from 434 and 405 frames. The stack preserves those results at `z = −1` and `z = 1`. Stable three-site Kriging estimates the interior layers. Choose **Raw cells** in the viewer to inspect the numerical field. All panels share one conductivity-change scale (Δσ). [Measurements and reproduction steps](examples/eithost/README.md)

**[Download Windows CPU setup](https://github.com/CBZ199671/PyEIDORS/releases/download/v1.5.0/PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe)** · [EitHost GUI](https://github.com/CBZ199671/EitHost/releases/download/v2.0.25-pyeidors.1.5.0/EitHost-2.0.25-PyEIDORS-1.5.0-Windows-x64-Setup.exe) · [English manual](https://github.com/CBZ199671/PyEIDORS/releases/download/v1.5.0/PyEIDORS-1.5-Manual-en.pdf) · [Full release notes and downloads](https://github.com/CBZ199671/PyEIDORS/releases/tag/v1.5.0)

- **Run the example.** Open `PyEIDORS.exe` and select **Reconstruct → View result**. The Windows CPU edition includes Python and the numerical libraries. It runs without Docker or WSL.
- **Connect EitHost.** Choose **Help → PyEIDORS guide → Select backend folder** and confirm the folder containing `pyeidors.backend.json`. [Compatibility guide](docs/compatibility.md)
- **Develop with Python.** Use the [standalone API](docs/API.md) for streaming 2D reconstruction, two-plane pseudo-3D imaging and independent 3D inversion. The [volume example](examples/api/volume_3d.py) uses synthetic measurements and a tetrahedral mesh.

### Run 1.5 without EitHost

Use the 839 bundled frames to recompute both planes. The example exports stable pseudo-3D results and independently checks the historical interpolation against the reference.

```bash
uv venv --python 3.11
uv pip install -r requirements-eithost.txt .
uv run --no-project python examples/api/measurements.py --verify
uv run --no-project python examples/api/demo.py
```

Open the SVG panels in `results/api-measurements/` or read the raw HDF5 arrays. To export the historical five layers, choose **Legacy Kriging** in the launcher or add `--archive-kriging --output results/historical` to `measurements.py`. Historical mode preserves the original interpolation artifacts. [Python example](examples/api/measurements.py) · [EitHost integration](docs/eithost-1.5.md)

## Why PyEIDORS

- **Numerical consistency.** Compare reconstructed conductivity and predicted voltages with MATLAB/EIDORS using the same test case.
- **Forward and inverse modeling.** Generate a mesh, set electrode patterns, solve the forward problem and calculate a Jacobian for reconstruction.
- **Modular design.** In the original framework, `EITSystem` coordinates geometry, the forward model and inverse solvers. Each component can be replaced independently.
- **Reproducible experiments.** The [original research scripts](scripts/) and [saved outputs](results/) accompany the [SoftwareX paper](https://doi.org/10.1016/j.softx.2026.102704). The [1.5 measured example](examples/eithost/README.md) includes its own reference fields.

## Gallery & Validation

These experiments come from the original FEniCS and PyTorch workflow. The [SoftwareX article](https://doi.org/10.1016/j.softx.2026.102704) describes the models, datasets and validation.

### Absolute and difference imaging

<p align="center">
  <img src="pictures/Fig.%204.%20fig_absolute_vs_difference.png" alt="Fig. 4. Absolute and difference reconstruction of the same conductivity phantom." width="900" />
</p>

Absolute imaging estimates conductivity from boundary voltages. Difference imaging reconstructs a change relative to a reference measurement. In the [synthetic experiment](results/simulation_parity/run03_single_step/COMMAND.md), the two workflows use the same phantom and 208 measurements.

### Gauss–Newton absolute reconstruction

<p align="center">
  <img src="pictures/reconstruction_iterations.gif" alt="Animated Gauss–Newton iterations showing the conductivity estimate converging." width="600" />
</p>

The animation follows the conductivity estimate through successive iterations. Absolute-mode voltage RMSE reaches **8.23 × 10⁻⁸ V** in this example.

| Metric | Absolute mode | Difference mode |
|---|---:|---:|
| RMSE (V) | 8.23×10⁻⁸ | 7.68×10⁻⁵ |
| MAE (V) | 5.59×10⁻⁸ | 6.43×10⁻⁵ |
| Max. absolute error (V) | 2.60×10⁻⁷ | 1.47×10⁻⁴ |
| Pearson correlation | >0.9999 | 0.991 |
| Measurements | 208 | 208 |

### Simulation parity with MATLAB/EIDORS

<p align="center">
  <img src="pictures/Fig.%203.%20Simulation%20parity_combined.png" alt="Fig. 3. Ground truth, PyEIDORS, original and aligned EIDORS results, and differential voltages." width="900" />
</p>

Panels (a)–(e) show the target, the PyEIDORS single-step difference estimate, the raw and aligned EIDORS estimates, and the voltage traces. The simulated voltages were generated with the PyEIDORS forward model. This gives the matching inverse solver a modeling advantage. Mesh discretization, interpolation order and electrode boundary treatment can change residuals across implementations. This test measures numerical agreement on the chosen simulation. It provides no independent analytical reference or general accuracy ranking.

### Tank measurements

<p align="center">
  <img src="pictures/Fig.%205.%20compare_tank.png" alt="Fig. 5. Measured tank data reconstructed by PyEIDORS and MATLAB/EIDORS before and after alignment." width="900" />
</p>

Panels (b, c) show PyEIDORS and (d, e) show aligned EIDORS reconstructions. Panels (f, g) retain the original EIDORS orientation. The [normalized-current run](results/tank_final_results/difference_imaging_lam1.5/COMMAND.md) and [physical-current run](results/tank_final_results/difference_imaging_physical_bg0008_lam0.9/COMMAND.md) record the command lines used in the comparison.

<details>
<summary>Forward model and reconstruction settings for panels (b)–(e)</summary>

| Category | Parameter | b | c | d | e |
|---|---|---:|---:|---:|---:|
| Fwd. | Background conductivity (S/m) | 0.008 | 0.008 | 0.008 | 0.008 |
| Fwd. | Stimulation amplitude | 1.0 | 5e-5 | 1.0 | 5e-5 |
| Fwd. | Measurement gain | 10 | 10 | 10 | 10 |
| Fwd. | Contact impedance | 1e-6 | 1e-6 | 1e-6 | 1e-6 |
| Fwd. | Mesh radius | 0.025 | 0.025 | 0.025 | 0.025 |
| Fwd. | Number of electrodes | 16 | 16 | 16 | 16 |
| Fwd. | Number of nodes & elements | 1976 & 3806 | 1976 & 3806 | 1122 & 2130 | 1122 & 2130 |
| Inv. | Regularization lambda | 1.5 | 0.9 | 1.5 | 0.9 |
| Inv. | Regularization type | NOSER | NOSER | NOSER | NOSER |

</details>

### Bioimpedance imaging of a corn stalk

<p align="center">
  <img src="pictures/Fig.%206.%20corn_stem_reconstruction.png" alt="Fig. 6. Electrical heterogeneity in a corn stalk cross-section." width="900" />
</p>

Boundary measurements from a corn stalk reveal spatial variation in conductivity. The [original command](results/corn_stem_imaging/difference/COMMAND.md) specifies the measurement file, background conductivity and regularization.

## System Architecture

<p align="center">
  <img src="pictures/Fig.%201.%20pyeidors_architecture.png" alt="Fig. 1. FEniCS and PyTorch components of the original PyEIDORS framework." width="900" />
</p>

<p align="center">
  <img src="pictures/Fig.%202.%20Functional%20Workflow.png" alt="Fig. 2. Functional workflow from mesh preparation to forward modeling, inversion and visualization." width="900" />
</p>

```
Mesh Loading/Generation ──► Forward Model (Complete Electrode Model)
                                  │
                                  ▼
                      Jacobian Computation & Regularization
                                  │
                                  ▼
                      Modular Gauss-Newton Reconstruction
                                  │
                                  ▼
            Visualization · Synthetic Data · Result Analysis
```

| Component | Role |
| --- | --- |
| [Geometry](src/pyeidors/geometry/) | Generate meshes using Gmsh, import them with meshio and reload cached meshes. |
| [Forward model](src/pyeidors/forward/eit_forward_model.py) | Solve the Complete Electrode Model with FEniCS. |
| [Inverse solvers](src/pyeidors/inverse/) | Choose adaptive Gauss–Newton, EIDORS-style single-step difference imaging or sparse Bayesian learning. |
| [Visualization](src/pyeidors/visualization/) | Inspect geometry, conductivity, voltage errors and convergence. |
| [1.5 CPU operators](src/pyeidors/api/) | Reconstruct frames or sequences and combine registered planes without a running GUI. |

## Performance Benchmarks

The original warm-start experiments compare two ways to solve the single-step difference problem. A parameter-space solve forms an n × n system with one unknown per element. The Woodbury identity reduces the solve to an m × m system, where m is the number of measurements, typically 208.

```text
(JᵀJ + λR) δ = Jᵀd
(J R⁻¹ Jᵀ + λI) y = d,    δ = R⁻¹ Jᵀ y
```

NOSER supplies a diagonal R, so its inverse is inexpensive to apply. At refinement 12 the reported relative difference in δ was 8.66 × 10⁻⁹. Both solves had RMSE 0.4503 and the relative prediction difference was 5.10 × 10⁻¹⁰.

| Elements | Baseline (s) | Measurement-Space (s) | Speedup |
|---:|---:|---:|---:|
| 2,650 | 1.873 | 1.336 | **1.40×** |
| 5,702 | 5.848 | 2.356 | **2.48×** |
| 10,584 | 20.722 | 4.003 | **5.18×** |
| 14,650 | 46.465 | 5.313 | **8.74×** |
| 18,474 | 85.128 | 7.082 | **12.02×** |

<p align="center">
  <img src="pictures/benchmark_difference_runtime.png" alt="Original parameter-space reconstruction times by mesh size." width="900" />
</p>

<p align="center">
  <img src="pictures/benchmark_difference_runtime_measurement_6_24.png" alt="Measurement-space reconstruction times by mesh size." width="900" />
</p>

<p align="center">
  <img src="pictures/benchmark_difference_runtime_eidors.png" alt="MATLAB/EIDORS cold and cached difference reconstruction times." width="900" />
</p>

Cache state has a large effect on EIDORS timings. Compare matching initialization and cache conditions. The table describes the original implementation. See the [1.5 same-mesh CPU comparison](examples/benchmark/README.md) for separate voltage, Jacobian and inverse timings with controlled inputs.

```bash
python scripts/benchmarks/benchmark_difference_runtime.py --refinements 12 --compare-solvers --single-step-space measurement
```

## Quick Start

Use the main branch for the original research scripts. The classic framework uses FEniCS, CUQIpy and PyTorch in a Linux container. On Windows, Docker Desktop can run the classic workflow. For the standalone 1.5 CPU edition use the Windows setup or the Python commands above.

In Bash, clone the project and mount its root at `/root/shared`. This command pins the classic image recorded in the [runtime configuration](docker/runtime.env).

```bash
git clone https://github.com/CBZ199671/PyEIDORS.git
cd PyEIDORS
docker run --rm -it -v "$(pwd):/root/shared" -w /root/shared ghcr.io/cbz199671/pyeidors-env@sha256:962918716c328862a955fd1e84d14d64773149fca107be48ca391c5d5e393c68 bash
```

Inside the container, run the synthetic experiment from the repository root. For GPU examples add `--gpus all` to `docker run` on a machine with NVIDIA container support.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/run_synthetic_parity.py \
  --output-root results/local-simulation \
  --mode both \
  --save-forward-csv \
  --difference-solver single-step \
  --step-size-calibration \
  --phantom-center 0.3 0.2 \
  --phantom-radius 0.2 \
  --phantom-contrast 1.5 \
  --gn-regularization 1e-11
```

## Advanced Usage

The examples write into `results/local-*` subdirectories so you can compare them with the [original results](results/). Use `--eidors-csv` to supply MATLAB/EIDORS voltage traces. See [interoperability notes](docs/EIDORS_PYEIDORS_INTEROP.md) for data conventions.

<details>
<summary>Tank difference imaging</summary>

```bash
python scripts/run_single_step_diff_realdata.py \
  --csv data/measurements/tank/2025-11-14-22-18-02_1_10.00_50uA_3000Hz.csv \
  --background-sigma 0.008 \
  --lambda 0.9 \
  --pattern-amplitude 5e-05 \
  --output results/local-tank
```

[Original experiment command](results/tank_final_results/difference_imaging_physical_bg0008_lam0.9/COMMAND.md)

</details>

<details>
<summary>Corn stalk difference imaging</summary>

```bash
python scripts/run_single_step_diff_realdata.py \
  --csv data/measurements/EIT_DEV_Test/2025-09-23-00-01-56_10_10.00_100uA_2000Hz.csv \
  --background-sigma 0.15 \
  --lambda 0.5 \
  --transparent \
  --step-size-calibration \
  --output results/local-corn
```

[Original experiment command](results/corn_stem_imaging/difference/COMMAND.md)

</details>

<details>
<summary>Sparse Bayesian reconstruction with the original GPU settings</summary>

```bash
python scripts/run_sparse_bayesian_reconstruction.py \
  --csv data/measurements/tank/2025-11-14-22-18-02_1_10.00_50uA_3000Hz.csv \
  --metadata data/measurements/tank/2025-11-14-22-18-02_1_10.00_50uA_3000Hz.yaml \
  --mode difference \
  --reference-col 0 \
  --target-col 2 \
  --difference-calibration after \
  --measurement-gain 10 \
  --background-sigma 0.008 \
  --mesh-dir eit_meshes \
  --mesh-name mesh_16e_r0p025_ref10_cov0p5 \
  --mesh-radius 0.025 \
  --electrode-coverage 0.5 \
  --contact-impedance 1e-5 \
  --subspace-rank 64 \
  --linear-warm-start \
  --coarse-group-size 40 \
  --coarse-levels 96 48 \
  --coarse-iterations 1 \
  --block-iterations 2 \
  --block-size 64 \
  --solver fista \
  --use-gpu \
  --gpu-dtype float32 \
  --output-root results/local-sparse
```

[Original experiment command](results/tank_final_results/sparse_bayesian_physical_bg0008_v1_0/COMMAND.md)

</details>

### Data, visualization and tests

- [Measurement format](docs/MEASUREMENT_DATA_SPEC.md) and [electrode orientation](docs/ELECTRODE_Y_AXIS_POSITIONING.md) describe the input matrices and metadata. `create_synthetic_data` configures noise, target position and conductivity.
- The [basic example](examples/basic_usage.py), [system test](tests/unit/test_complete_eit_system.py) and [mesh tests](tests/unit/test_optimized_mesh_generator.py) cover initialization, electrode layout and reconstruction.
- [File organization](FILE_ORGANIZATION.md) · [Docker and local builds](docs/DOCKER.md) · [Building 1.5](packaging/windows/README.md) · [Original 1.x introduction](https://github.com/CBZ199671/PyEIDORS/blob/a62f8da04f18894ca3bef86f887bc80991b026c1/README.md)
- [Measured dataset](https://doi.org/10.17632/jpmshx9kkh.2) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Citation

If you use PyEIDORS in your research, please cite the published software paper.

Chen, B.-Z., Lin, Y.-B., Xiang, Y., Zhang, L.-D., Wang, A.-W., Fan, L.-F., Wang, Z.-Y., & Huang, L. (2026).
PyEIDORS: An open-source python toolkit for EIT forward modeling and reconstruction of simulated and experimental data.
*SoftwareX, 34*, Article 102704. <https://doi.org/10.1016/j.softx.2026.102704>

<details>
<summary>BibTeX</summary>

```bibtex
@article{Chen2026PyEIDORS,
  author  = {Chen, Bing-Zhou and Lin, Yu-Bin and Xiang, Yang and Zhang, Liu-Deng and
             Wang, Ao-Wen and Fan, Li-Feng and Wang, Zhong-Yi and Huang, Lan},
  title   = {{PyEIDORS}: An open-source python toolkit for {EIT} forward modeling
             and reconstruction of simulated and experimental data},
  journal = {SoftwareX},
  year    = {2026},
  volume  = {34},
  pages   = {102704},
  doi     = {10.1016/j.softx.2026.102704}
}
```

</details>

## Affiliation, Laboratory, and Funding

| Item | Details |
|---|---|
| Laboratory | 455 Lab |
| Location | Beijing, China |
| Affiliation | College of Information and Electrical Engineering, China Agricultural University |
| Lab Head | Prof. Lan Huang, Prof. Zhong-Yi Wang, and Assoc. Prof. Lifeng Fan |

455 Lab focuses on plant electrophysiological phenotyping, crop root phenotyping, and the monitoring of crop water status. Building on Electrical Impedance Tomography (EIT), the lab develops methods for real-time, in situ, and non-destructive monitoring of electrical conductivity distributions in root zones, ears of corn, and related plant tissues. PyEIDORS is developed within this research context to support advanced EIT modeling, reconstruction, and experimental analysis.

**Funding Statement.** This work was supported by the National Natural Science Foundation of China [Grant Number 62271488].
