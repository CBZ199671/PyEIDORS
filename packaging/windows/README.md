# Build PyEIDORS 1.5.0

[简体中文](README.zh-CN.md) · [User manual](../../docs/manual.html)

A clean checkout or the complete `-Source.zip` is sufficient. Git history is unnecessary. Python 3.10–3.12 is supported. Use an isolated environment. The CPU edition does not require Docker at build or run time.

## 1. Prepare the backend and SDK

In Bash on Linux or WSL, from the repository root with uv available, run the following. The expected case is round 549 with both planes. The preview must match both archived 2D fields and preserve both endpoints with no clipping in stable mode.

```bash
uv venv --python 3.11
uv pip install -r requirements-eithost.txt .
OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/eithost/reproduce.py --paper --output results/paper-1.5
uv build --wheel --out-dir dist
.venv/bin/python packaging/source.py
```

If only the source archive is needed, run `python3 packaging/source.py --source-only`. The explicit list in `packaging/public-files.txt` keeps local files out. Add intended new source files there before packaging. Preview and wheel files enter the SDK ZIP separately. Avoid private settings in any listed file.

For an optional Linux amd64 image, follow [the Docker instructions](../../docs/DOCKER.md). Use the same Dockerfile and requirements as this checkout. After preparing the slim image in the local Docker engine, run these commands.

```bash
source docker/runtime.env
mkdir -p dist/runtime
docker save --output "dist/runtime/$OFFLINE_ARCHIVE" "$SLIM_IMAGE"
```

## 2. Assemble the Windows CPU ZIP

On Windows x64 open Windows PowerShell in the same revision's source root. Supply the `dist` folder from step 1. Copy only the SDK archive and optional image if working across systems. Use a clean output folder. The builder uses uv-managed CPython 3.11.14 x64 and the .NET Framework 4.8 C# compiler. It copies the runtime, the three pinned numerical wheels and their licenses, compiles the launcher and checks its CPU worker.

```powershell
$root = (Get-Location).Path
$dist = Join-Path $root 'dist'
$artifacts = Join-Path $root 'build\packages'
uv python install 3.11.14
$params = @{
    SourceZip = Join-Path $dist 'PyEIDORS-1.5.0-EitHost.zip'
    OutputDirectory = $artifacts
}
& .\packaging\windows\build-windows.ps1 @params
```

For both Windows editions add `$params.ImageArchive = Join-Path $dist 'runtime\pyeidors-eithost-1.5.0-linux-amd64.tar'` and `$params.AlsoCpuOnly = $true` before calling the builder. A first build may need network access. For an offline build, `-Packages` accepts a dedicated target with just the three pinned Windows wheels.

## 3. Build the per-user installer

Use [Inno Setup 7.1.1](https://jrsoftware.org/inno-setup/downloads) with the English and Simplified Chinese messages. Set `$iscc` to the actual compiler location if it is not on PATH.

```powershell
$iscc = (Get-Command ISCC.exe).Source
$zip = Join-Path $artifacts 'PyEIDORS-1.5.0-Windows-x64-CPU.zip'
& .\packaging\setup\build-setup.ps1 -Archive $zip -Iscc $iscc -OutputDirectory $artifacts
```

The installer is built from the fresh CPU ZIP alone. Do not point the packager at a working installation. Setup supports `/PORTABLE=1` for a test extraction to an empty directory without a shortcut or uninstall registration. Run the measured example and select the folder in EitHost before publishing. A signature requires the publisher's own signing process.

## 4. Manuals

The checked-in HTML versions work offline. To regenerate them in a development environment, run `python examples/api/measurements.py --verify` then `python packaging/manual.py results/api-measurements`. On Windows print each manual with `packaging\windows\print-manual.ps1` and local Chrome or Edge. To include both PDFs in step 2 add the paths to `$params` before invoking the builder.

```powershell
$en = Join-Path $root 'build\manual-en.pdf'
$zh = Join-Path $root 'build\manual-zh.pdf'
& .\packaging\windows\print-manual.ps1 -ManualHtml (Join-Path $root 'docs\manual.html') -OutputPdf $en
& .\packaging\windows\print-manual.ps1 -ManualHtml (Join-Path $root 'docs\manual.zh-CN.html') -OutputPdf $zh
$params.EnglishManualPdf = $en
$params.ManualPdf = $zh
```
