# PyEIDORS 1.5.0 · CPU imaging and EitHost integration

**Windows x64** · **Python 3.10–3.12** · [简体中文](https://github.com/CBZ199671/PyEIDORS/blob/v1.5.0/RELEASE.zh-CN.md)

## What's new in 1.5

- **Imaging on Windows.** Run the included CPU backend directly, select it in EitHost, or use the optional Docker runtime. The classic FEniCS workflow remains available.
- **Measured 2D and pseudo-3D.** Reconstruct 434 lower and 405 upper frames with independent filters on a 2,650-triangle mesh. Stable three-site Kriging preserves the endpoints. Wider neighborhoods use a corrected covariance geometry.
- **Continuous views.** The viewer interpolates area-weighted node values. Select **Raw cells** to inspect the original field. HDF5 stores the numerical arrays and VTU provides both cell and display data.
- **Independent development.** Use Python or JSON for single frames, sequences, paired planes and a separate simulated 3D CEM inverse problem. The demos and manuals are available in English and Chinese.

## Choose one download

| Need | Release asset |
| --- | --- |
| Windows installer, recommended | `PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe` |
| Portable Windows CPU | `PyEIDORS-1.5.0-Windows-x64-CPU.zip` |
| Windows CPU plus an offline Linux amd64 Docker image | `PyEIDORS-1.5.0-Windows-x64.zip` |
| Python package for an existing environment | `pyeidors-1.5.0-py3-none-any.whl` |
| Source, wheel, measured examples and precomputed viewer | `PyEIDORS-1.5.0-EitHost.zip` |
| Source for building or review | `PyEIDORS-1.5.0-Source.zip` |

The Windows CPU editions include a Python 3.11.14 runtime. They need Windows 10/11 x64 and .NET Framework 4.8 for the launcher. They run offline without Docker, WSL, a GPU, acquisition hardware or the EitHost GUI. The optional image runs the CPU solver under `docker-pyeidors-1.5`. It requires Docker in Linux containers mode. The ZIP with EitHost in its name is a backend SDK. Download the GUI from [EitHost Releases](https://github.com/CBZ199671/EitHost/releases).

## First result

1. Run setup or extract one ZIP into a writable local folder. Start **PyEIDORS 1.5 → Reconstruct → View result**. Keep round 549, both planes, five layers and the reference check enabled.
2. For an API walkthrough, select **API demos → View result**. The English and Chinese manuals are in `docs`. The standalone SDK also supports JSON requests, streaming and HDF5/VTU exports.
3. In the paired EitHost build, open **Help → PyEIDORS guide → Select backend folder**. Choose `%LOCALAPPDATA%\Programs\PyEIDORS-1.5` or your own folder containing `pyeidors.backend.json`. Allow the self-test to finish. Repeat after moving a portable copy.

## Reproduction and compatibility

The [published measurements](https://doi.org/10.17632/jpmshx9kkh.2) include 839 frames across two planes. Round 549 checks both 2D fields and generates three stable interior layers. To compare the historical five planes and relative variance, select **Legacy Kriging** or add `--archive-kriging` to `--paper`. The historical mode can reproduce speckles. The full 3D demonstration is a separate simulation. The solver uses the complete electrode model with pinned CPU dependencies. Legacy FEniCS workflows still use their own environment.

The installer adds a Start menu shortcut for the current user. Remove it through Windows Installed apps. Legacy WSL-capable hosts can use the compatibility launcher. Use the [API guide](https://github.com/CBZ199671/PyEIDORS/blob/v1.5.0/docs/API.md) and [compatibility table](https://github.com/CBZ199671/PyEIDORS/blob/v1.5.0/docs/compatibility.md) for details.

These Windows binaries are unsigned. Use trusted downloads and compare the file hash with `SHA256SUMS.txt`. See the source license and third-party notices for component and dataset terms.
