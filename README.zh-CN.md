# PyEIDORS 1.5

**[下载 Windows CPU 安装包](https://github.com/CBZ199671/PyEIDORS/releases/download/v1.5.0/PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe)** · [1.5.0 全部附件](https://github.com/CBZ199671/PyEIDORS/releases/tag/v1.5.0) · [EitHost 上位机安装包](https://github.com/CBZ199671/EitHost/releases/download/v2.0.25-pyeidors.1.5.0/EitHost-2.0.25-PyEIDORS-1.5.0-Windows-x64-Setup.exe)

[English](README.md) · [版本说明](RELEASE.zh-CN.md) · [独立 API](docs/API.zh-CN.md) · [实测复现](examples/eithost/README.zh-CN.md) · [EitHost 兼容性](docs/compatibility.zh-CN.md)

PyEIDORS 1.5.0 支持二维电导率变化重构、连续时序处理和双平面五层伪三维显示。独立三维求解器配有四面体模型与仿真测量示例。Python API、Windows 启动器和 EitHost 接入使用同一套 CPU 实现。

## Windows 快速开始

1. 从 [Releases](https://github.com/CBZ199671/PyEIDORS/releases) 下载 **PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe**。也可将 **Windows-x64-CPU.zip** 完整解压到本地可写的短路径。启动器需要 .NET Framework 4.8。CPU 版自带 Python 和数值库，无需另装 Python、WSL、Docker 或 GPU 环境。
2. 从开始菜单启动 **PyEIDORS 1.5** 或双击 **PyEIDORS.exe**。在右上角选中文。点击 **开始重构 → 查看结果** 复现第 549 轮的两层实测结果。点击 **开发示例 → 查看结果** 运行编程示例。报告写到 `results/`。用浏览器本地打开[快速指南](docs/start.zh-CN.html)和[技术手册](docs/manual.zh-CN.html)。
3. 需要上位机时，另装 [EitHost](https://github.com/CBZ199671/EitHost/releases)。在 **帮助 → PyEIDORS 使用指南 → 选择后端目录** 确认 `%LOCALAPPDATA%\Programs\PyEIDORS-1.5`，或选择含 `pyeidors.backend.json` 的自定义目录。自检通过后会保存选择。

迁移便携版请复制完整文件夹，在 EitHost 中重新选择后端。更新前先结束采集，备份结果。安装版与便携版分开存放。

## 脱离 GUI 使用 API

在源码根目录使用 [uv](https://docs.astral.sh/uv/) 和 64 位 Python 3.10–3.12。发行包使用 Python 3.11.14。建议新建虚拟环境，避免与原有版本混用依赖。

```sh
uv venv --python 3.11
uv pip install -r requirements-eithost.txt .
uv run --no-project python examples/api/measurements.py --verify
uv run --no-project python examples/api/demo.py
```

已有合适的虚拟环境时可执行 `python -m pip install -r requirements-eithost.txt .`。单独发布的 wheel 包含求解器、命令行入口和网格。示例、实测摘录和手册随源码包或 SDK 开发包提供。

```python
from pyeidors.api import Solver2D, reconstruct_pseudo3d

def two_planes(reference_a, target_a, reference_b, target_b):
    solver = Solver2D()
    a = solver.reconstruct(reference_a, target_a)
    b = solver.reconstruct(reference_b, target_b)
    return reconstruct_pseudo3d(a, b, layers=5)
```

完整时序、权重和参考场对比见[实测示例](examples/api/measurements.py)。数组顺序、JSON 请求、流式处理、VTU 和 HDF5 导出见 [API 手册](docs/API.zh-CN.md)。

## 复现范围

第 549 轮使用上下两层共 839 帧、每帧 208 通道的测量数据。各层网格包含 2,650 个三角形。参考校验比较数值场。中间三层为插值结果，没有额外实测信息。更换数据时需要核对电极顺序、单位、参考帧和时序。独立三维示例使用仿真数据演示体积反演。

轻量 CPU 求解器采用完整电极模型，无需加载 FEniCS。[可选 Docker 路线](docs/DOCKER.zh-CN.md) 通过 `docker-pyeidors-1.5` 运行相同的 1.5 CPU 计算环境。原有依赖 FEniCS 或 PyTorch 的研究模块需要各自的环境。

## 构建与引用

参阅[从源码构建](packaging/windows/README.zh-CN.md)、[接入 EitHost](docs/eithost-1.5.zh-CN.md)及[成对基准测试](examples/benchmark/README.zh-CN.md)。`-Source.zip` 只含项目文件，`-EitHost.zip` 开发包另附 wheel 和预计算预览，两者都不含 Windows 应用程序。

示例测量摘自[公开数据集](https://doi.org/10.17632/jpmshx9kkh.2)。使用时请引用[软件论文](https://doi.org/10.1016/j.softx.2026.102704)，记录软件版本、网格、运行配置与轮次。许可见 [LICENSE](LICENSE) 与[第三方说明](THIRD_PARTY_NOTICES.md)。

## 早期研究工作流

原有的 FEniCS 和 PyTorch 环境、参考实验及 EIDORS 对照见[原版指南与图例](https://github.com/CBZ199671/PyEIDORS/blob/a62f8da04f18894ca3bef86f887bc80991b026c1/README.md)。主分支保留[基准测试脚本](scripts/benchmarks/)和[研究示例](demos/)。

## 论文引用

Chen, B.-Z., Lin, Y.-B., Xiang, Y., Zhang, L.-D., Wang, A.-W., Fan, L.-F., Wang, Z.-Y., & Huang, L. (2026). [PyEIDORS: An open-source python toolkit for EIT forward modeling and reconstruction of simulated and experimental data](https://doi.org/10.1016/j.softx.2026.102704). *SoftwareX, 34*, 102704.

## 实验室、单位与基金支持

| 项目 | 信息 |
|---|---|
| 实验室 | 455 Lab |
| 地点 | 中国，北京 |
| 单位 | 中国农业大学信息与电气工程学院 |
| 实验室负责人 | 黄岚教授、王忠义教授、范利锋副教授 |

455 Lab 聚焦植物电生理表型、作物根系表型与作物水分状态监测。EitHost 和 PyEIDORS 服务于该研究背景下实时、原位、无损的 EIT 实验。

本项目得到国家自然科学基金（项目编号：62271488）支持。
