# PyEIDORS 1.5.0 for EitHost

[中文](QUICKSTART.zh-CN.md) · [Quick start](../docs/start.html) · [Manual](../docs/manual.html) · [API and examples](../docs/API.md) · [Compatibility](../docs/compatibility.md)

Reconstruct two 2D fields and a five-layer display for Figure 6D, cycle 549. The included example uses 839 frames with 208 voltage channels each. It runs on CPU without EitHost, acquisition hardware, a GPU or a second-generation backend.

The stable three-site default preserves both measured planes. Choose **Raw cells** in the viewer to inspect their values. Select **Legacy Kriging** or add `--archive-kriging` to `--paper` for the original five-plane comparison, including historical artifacts.

## First run

1. On Windows x64, run **PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe** or extract the whole CPU ZIP to an empty, writable local directory. Setup defaults to **%LOCALAPPDATA%\Programs\PyEIDORS-1.5**. It includes an isolated Python runtime and the solver. The launcher requires .NET Framework 4.8. The local build is unsigned. Use only trusted packages.
2. Open **PyEIDORS.exe → Reconstruct → View result**. Keep both planes, cycle 549, five layers and the reference check selected. Click **中文** to switch languages.
3. To try the API, choose **API demos → View result** or double-click `Run-Demos.cmd`. Inspect the interactive 3D section, the JSON request and the exported arrays. The volume example is a separate simulation.

The two printable manuals are in the Windows package under `docs/`, with filenames ending in `-en.pdf` and `-zh.pdf`. The [English](../docs/manual.html) and [Chinese](../docs/manual.zh-CN.html) HTML manuals work offline in the source ZIP too.

A precomputed viewer is available in the release under `preview/index.html`. The numerical report is `preview/report.json`. Keep `preview/volume.xdmf` and `preview/volume.h5` together for ParaView.

## Select the backend in EitHost

Install the EitHost GUI separately or extract its portable ZIP. Keep its DLLs beside `EitHost.App.exe`. Choose **Help → PyEIDORS guide → Select backend folder** and point to the installed or extracted folder containing `pyeidors.backend.json`. The host saves the Windows CPU selection after self-test. Start EitHost directly on future runs.

- Choose **Windows-x64** without the CPU suffix for the extra offline Linux image. Start Docker Desktop in Linux containers mode and choose `docker-pyeidors-1.5` in EitHost. This bundle also supports local CPU.
- An older host with WSL worker support can use **Connect EitHost → Older EitHost versions (WSL2)** in the launcher. See [setup and profiles](../docs/eithost-1.5.md).
- The **PyEIDORS-1.5.0-EitHost.zip** SDK bundle contains the backend code, wheel, examples and Docker scripts. Obtain the GUI separately. On Windows, `Start-PyEIDORS.cmd` runs the Docker example and `Setup-EitHost.cmd` prepares a Docker backend. An optional offline image goes under `runtime/`.

## Develop without the GUI

In a Python 3.10–3.12 virtual environment install `python -m pip install ./sdk/pyeidors-1.5.0-py3-none-any.whl` and run `python examples/api/demo.py`. The Windows edition already provides `runtime\win64\python.exe`. See the [SDK reference](../docs/API.md), [measured data guide](../examples/eithost/README.md), [legacy baseline](../examples/eithost/legacy.md) and [same-mesh CPU comparison](../examples/benchmark/README.md).

## Recompute from source using Docker

Run one command at the package root. With no local or bundled image, the first build requires network access. The solver container runs with networking disabled.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -Paper
```

```bash
bash examples/eithost/run.sh --paper
```

After PASS, open `results/paper-1.5/index.html` and `report.json`. Add `-NoReference` or `--no-reference` to skip comparison. The measurement input is separate from the optional reference. Middle planes are interpolated estimates with no cross-plane voltage observations.

[Source license](../LICENSE) · [EitHost license](../examples/eithost/case/EitHost-LICENSE.txt) · [Data DOI](https://doi.org/10.17632/jpmshx9kkh.2) · [PyEIDORS](https://github.com/CBZ199671/PyEIDORS) · [EitHost](https://github.com/CBZ199671/EitHost)
