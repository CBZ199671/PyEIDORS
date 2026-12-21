# PyEIDORS 1.5

**[Download Windows CPU setup](https://github.com/CBZ199671/PyEIDORS/releases/download/v1.5.0/PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe)** · [All 1.5.0 downloads](https://github.com/CBZ199671/PyEIDORS/releases/tag/v1.5.0) · [EitHost GUI setup](https://github.com/CBZ199671/EitHost/releases/download/v2.0.25-pyeidors.1.5.0/EitHost-2.0.25-PyEIDORS-1.5.0-Windows-x64-Setup.exe)

[简体中文](README.zh-CN.md) · [Release notes](RELEASE.md) · [Standalone API](docs/API.md) · [Measured example](examples/eithost/README.md) · [EitHost compatibility](docs/compatibility.md)

PyEIDORS 1.5.0 reconstructs 2D conductivity changes, processes sequences and combines two measured planes into a five-layer pseudo-3D display. A separate 3D solver uses a tetrahedral model and simulated measurements. The API, Windows launcher and EitHost worker share the CPU implementation.

## Windows in three steps

1. From [Releases](https://github.com/CBZ199671/PyEIDORS/releases) choose **PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe**. For a portable copy, extract the complete **Windows-x64-CPU.zip** instead. Use a short writable local folder. The standalone launcher uses .NET Framework 4.8 and includes Python and its numerical dependencies. There is no separate Python, WSL, Docker or GPU setup for this edition.
2. Start **PyEIDORS 1.5** from the Start menu or open **PyEIDORS.exe**. Select **Reconstruct → View result** for both measured planes at round 549. **API demos → View result** runs the programming examples. Reports are written under `results/`. The [offline guide](docs/start.html) and [technical manual](docs/manual.html) open locally in a browser.
3. For a graphical host, install [EitHost](https://github.com/CBZ199671/EitHost/releases) separately. In **Help → PyEIDORS guide → Select backend folder**, confirm `%LOCALAPPDATA%\Programs\PyEIDORS-1.5` or your chosen path containing `pyeidors.backend.json`. Wait for self-test. EitHost remembers the selection.

Keep the complete folder when moving a portable copy. Select the new backend again in EitHost. Before upgrading, back up your results and end any active acquisition. Setup and portable copies belong in separate folders.

## Use the API without the GUI

From a source checkout with [uv](https://docs.astral.sh/uv/) and 64-bit Python 3.10–3.12, run the following commands. The release uses Python 3.11.14. Use a fresh environment to avoid mixing dependencies from another PyEIDORS installation.

```sh
uv venv --python 3.11
uv pip install -r requirements-eithost.txt .
uv run --no-project python examples/api/measurements.py --verify
uv run --no-project python examples/api/demo.py
```

If you already have a suitable virtual environment, `python -m pip install -r requirements-eithost.txt .` works too. An installable wheel is available under Releases. The wheel contains the solver, CLI and meshes. Download the source or SDK bundle for examples, archived measurements and manuals.

```python
from pyeidors.api import Solver2D, reconstruct_pseudo3d

def two_planes(reference_a, target_a, reference_b, target_b):
    solver = Solver2D()
    a = solver.reconstruct(reference_a, target_a)
    b = solver.reconstruct(reference_b, target_b)
    return reconstruct_pseudo3d(a, b, layers=5)
```

Use [the measured example](examples/api/measurements.py) for the full temporal sequence, weights and reference comparison. See [the API](docs/API.md) for array order, JSON requests, streaming, VTU and HDF5 exports.

## Reproduction and limits

Round 549 uses 839 frames across two planes, each with 208 voltage channels. A common mesh has 2,650 triangles per plane. The reference check compares numerical fields. The three intermediate planes are interpolated and contain no additional measurements. Other data need the correct electrode order, units, references and timing. The independent 3D example demonstrates volume inversion using synthetic input.

The lightweight CPU solver uses the complete electrode model. It does not load FEniCS. The optional [Docker environment](docs/DOCKER.md) runs the 1.5 CPU stack under `docker-pyeidors-1.5`. Earlier research modules that import FEniCS or PyTorch require their respective environments.

## Build and attribution

See [Build from source](packaging/windows/README.md), [EitHost integration](docs/eithost-1.5.md) and [the paired benchmark](examples/benchmark/README.md). The `-Source.zip` contains only project files. The `-EitHost.zip` SDK bundle adds a wheel and a preview. Neither archive contains the Windows application.

The included measurement excerpts are from the [published dataset](https://doi.org/10.17632/jpmshx9kkh.2). Cite the software [article](https://doi.org/10.1016/j.softx.2026.102704) and record the versions, mesh, profiles and cycle used. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Original research workflows

The [original guide and gallery](https://github.com/CBZ199671/PyEIDORS/blob/a62f8da04f18894ca3bef86f887bc80991b026c1/README.md) covers the classic FEniCS and PyTorch environment, reference experiments and EIDORS comparisons. The [benchmark scripts](scripts/benchmarks/) and [demos](demos/) remain available in the main branch.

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
