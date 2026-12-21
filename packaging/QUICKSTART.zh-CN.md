# PyEIDORS 1.5.0 · EitHost

[English](QUICKSTART.md)

默认显示英文，可在启动器右上角选择 **中文**。两份 PDF 在 Windows 包的 `docs/` 目录中，文件名分别以 `-en.pdf` 和 `-zh.pdf` 结尾。

从 839 组 208 通道测量输入重建 EitHost 图 6D 第 549 轮的上下两个二维场，再计算五层伪三维场和相对方差。后端与独立脚本使用同一套 CPU 算子。无需 PyEIDORS 二代、GPU、上位机或采集硬件。

- 交互预览 `preview/index.html` 可离线打开。切换归档色标、单元变化和相对方差，拖动分层视图旋转。数值验证见 报告 `preview/report.json`。ParaView 可直接打开 volume.xdmf `preview/volume.xdmf`，保留同目录的 volume.h5。
- [复现指南](../examples/eithost/README.zh-CN.md) 包含单层计算、其他轮次、读取原始归档、轻量 CPU 环境及 Python 调用示例。
- [EitHost 接入](../docs/eithost-1.5.zh-CN.md) 在 WSL 中默认使用 `docker-pyeidors-1.5`，Windows 直连默认选 CPU，说明 Docker 和 CPU 路线、算法与性能边界，附 Windows .NET 对接验证。
- [一代静态对照](../examples/eithost/legacy.zh-CN.md) 保留原有的 3,806 单元 FEniCS 数值基准。

[技术手册](../docs/manual.zh-CN.html) · [API 和一键示例](../docs/API.zh-CN.md) · [后端兼容与切换](../docs/compatibility.zh-CN.md) · [FEniCS 同网格对照](../examples/benchmark/README.zh-CN.md)

默认采用稳定三邻域，查看器的“原始单元”显示原始单元值。需要逐项对照历史五层时勾选“复现旧插值”或在 `--paper` 后加 `--archive-kriging`，此模式可能保留斑点。

## 从这里开始

在新版 EitHost 中可直接点 **帮助 → PyEIDORS 使用指南 → 选择后端目录**。想从示例代码入手，在 PyEIDORS.exe 中点 **开发示例 → 查看结果** 或双击 `Run-Demos.cmd`。源码用户安装 SDK 后在根目录运行 `python examples/api/demo.py`。结果页含实测比对、三维交互切面和导出文件。

双击打开 [中英文使用指南](../docs/start.html?lang=zh)。Windows x64 运行 **PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe**，默认安装在 **%LOCALAPPDATA%\Programs\PyEIDORS-1.5**。如选便携版，请完整解压到本地可写的空目录，双击 **PyEIDORS.exe → 开始重构 → 查看结果**。默认离线处理内置数据，无需安装 Python 或 Docker。

- **Windows-x64-CPU** 自带本机求解器。新版 EitHost 的「物理运行环境」直接选择 **PyEIDORS 1.5 · Windows CPU**，然后选本包中包含 `PyEIDORS.exe` 的目录。自检成功后上位机记住选择。
- **Windows-x64** 额外提供离线 Linux 镜像。若使用 Docker，启动 Docker Desktop（Linux 容器），在兼容版 EitHost 中选择 `docker-pyeidors-1.5`，指定同一个解压目录。老版本上位机可从启动器展开 WSL2 兼容设置。
- **PyEIDORS-1.5.0-EitHost.zip** 开发包 适合开发者和 Linux 用户。Windows 源码包可用 `Start-PyEIDORS.cmd` 运行样例，`Setup-EitHost.cmd` 准备后端，两者都使用 Docker。可将独立发布的离线镜像放在 `runtime/` 下。

## 独立开发

在 Python 3.10–3.12 的项目环境执行 `python -m pip install ./sdk/pyeidors-1.5.0-py3-none-any.whl`。然后可运行 `python examples/api/measurements.py --verify`。Windows 便携版直接用 `runtime\win64\python.exe` 代替 `python` 即可，无需安装 wheel。参阅 [Python 与 JSON 接口](../docs/API.zh-CN.md)，涵盖二维、时序、伪三维和独立的三维四面体求解器。

## 命令行重算

在含 `pyeidors.backend.json` 的根目录执行。源码包使用 Docker Desktop 的 Linux 容器或 Linux Docker Engine。自动模式优先使用轻量镜像，支持原一代缓存。首次缺少本地或离线镜像时，会联网构建专用 CPU 环境。计算容器禁用网络。

**Windows PowerShell**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -Paper
```

**Linux 或 WSL2**

```bash
bash examples/eithost/run.sh --paper
```

命令行看到 PASS 后打开 `results/paper-1.5/index.html`。输入和验证文件分开存储。追加 `-NoReference` 或 `--no-reference` 即可完全跳过参考结果。重算不需要预览文件。


[源码许可](../LICENSE) · [EitHost 许可](../examples/eithost/case/EitHost-LICENSE.txt) · [数据 DOI](https://doi.org/10.17632/jpmshx9kkh.2)
