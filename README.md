# PyEIDORS 1.5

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

Round 549 uses 839 frames across two planes, each with 208 voltage channels. A common mesh has 2,650 triangles per plane. Stable three-site Kriging preserves the measured inputs. The reference check covers both 2D fields. Choose **Raw cells** to inspect cell values or **Legacy Kriging** to reproduce the historical five-plane reference, including its artifacts. The three intermediate planes are interpolated and contain no additional measurements. Other data need the correct electrode order, units, references and timing. The independent 3D example demonstrates volume inversion using synthetic input.

The lightweight CPU solver uses the complete electrode model. It does not load FEniCS. The optional [Docker environment](docs/DOCKER.md) runs the 1.5 CPU stack under `docker-pyeidors-1.5`. Earlier research modules that import FEniCS or PyTorch require their respective environments.

## Build and attribution

See [Build from source](packaging/windows/README.md), [EitHost integration](docs/eithost-1.5.md) and [the paired benchmark](examples/benchmark/README.md). The `-Source.zip` contains only project files. The `-EitHost.zip` SDK bundle adds a wheel and a preview. Neither archive contains the Windows application.

The included measurement excerpts are from the [published dataset](https://doi.org/10.17632/jpmshx9kkh.2). Cite the software [article](https://doi.org/10.1016/j.softx.2026.102704) and record the versions, mesh, profiles and cycle used. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
