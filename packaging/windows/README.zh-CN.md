# 构建 PyEIDORS 1.5.0

[English](README.md) · [使用手册](../../docs/manual.zh-CN.html)

可以使用干净的仓库或完整的 `-Source.zip`，无需 Git 历史。Python 支持 3.10–3.12。请使用独立环境。CPU 版的构建和运行均可脱离 Docker。

## 1. 准备后端和 SDK

在 Linux 或 WSL 中进入源码根目录，用 Bash 和 uv 执行以下命令。内置第 549 轮示例包含上下两层，打包前核对二维参考场和稳定伪三维的端面及截断计数。

```bash
uv venv --python 3.11
uv pip install -r requirements-eithost.txt .
OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/eithost/reproduce.py --paper --output results/paper-1.5
uv build --wheel --out-dir dist
.venv/bin/python packaging/source.py
```

仅需源码包时执行 `python3 packaging/source.py --source-only`。脚本只接收 `packaging/public-files.txt` 列出的源码文件，新增文件需在检查公开范围后加入清单。预览和 wheel 单独写入 SDK 开发包。

如需可选的 Linux amd64 镜像，请按[容器说明](../../docs/DOCKER.zh-CN.md)使用相同版本的 Dockerfile 和依赖。轻量镜像在本地引擎中准备好后执行以下命令。

```bash
source docker/runtime.env
mkdir -p dist/runtime
docker save --output "dist/runtime/$OFFLINE_ARCHIVE" "$SLIM_IMAGE"
```

## 2. 组装 Windows CPU 便携版

在 Windows x64 使用 Windows PowerShell，进入同一版本的源码根目录。将上一步的 SDK 压缩包及所需镜像放在对应的 `dist` 路径。构建脚本使用 uv 管理的 CPython 3.11.14 x64 与 .NET Framework 4.8 C# 编译器，收集运行时、三项固定数值依赖和许可，编译启动器并进行 CPU 自检。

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

若需同时生成带镜像版，请先设置 `$params.ImageArchive = Join-Path $dist 'runtime\pyeidors-eithost-1.5.0-linux-amd64.tar'` 和 `$params.AlsoCpuOnly = $true`，再执行构建。首次获取依赖可能需要网络。离线构建时，可用 `-Packages` 指向仅含三个指定 Windows 依赖的临时目录。

## 3. 生成当前用户安装程序

使用含英中语言文件的 [Inno Setup 7.1.1](https://jrsoftware.org/inno-setup/downloads)。若编译器不在 PATH，请将 `$iscc` 设为其实际完整路径。

```powershell
$iscc = (Get-Command ISCC.exe).Source
$zip = Join-Path $artifacts 'PyEIDORS-1.5.0-Windows-x64-CPU.zip'
& .\packaging\setup\build-setup.ps1 -Archive $zip -Iscc $iscc -OutputDirectory $artifacts
```

仅用刚生成的 CPU 压缩包构建安装程序。不要将使用中的安装目录作为输入。测试时可传 `/PORTABLE=1`，只向空目录解包，无快捷方式及卸载注册。发布前运行实测示例，并在 EitHost 中选择该目录验证。签名需由发布者另行完成。

## 4. 手册

仓库内已有可离线打开的双语 HTML。重新生成时，在开发环境依次运行 `python examples/api/measurements.py --verify` 和 `python packaging/manual.py results/api-measurements`。Windows 版使用本机 Chrome 或 Edge 打印。要把两份 PDF 写入便携版和安装包，请在第 2 步执行构建命令前设置以下参数。

```powershell
$en = Join-Path $root 'build\manual-en.pdf'
$zh = Join-Path $root 'build\manual-zh.pdf'
& .\packaging\windows\print-manual.ps1 -ManualHtml (Join-Path $root 'docs\manual.html') -OutputPdf $en
& .\packaging\windows\print-manual.ps1 -ManualHtml (Join-Path $root 'docs\manual.zh-CN.html') -OutputPdf $zh
$params.EnglishManualPdf = $en
$params.ManualPdf = $zh
```
