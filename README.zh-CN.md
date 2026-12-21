# PyEIDORS

[English](README.md) · [1.5 新功能与下载](https://github.com/CBZ199671/PyEIDORS/releases/tag/v1.5.0#简体中文) · [一代图集](#图集与验证) · [Python API](docs/API.zh-CN.md) · [一代 Docker 环境](#一代快速开始) · [论文引用](#论文引用)

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![FEniCS](https://img.shields.io/badge/Classic-FEniCS-orange)](docs/DOCKER.zh-CN.md)
[![PyTorch](https://img.shields.io/badge/Classic-PyTorch-red)](docs/DOCKER.zh-CN.md)
[![Windows](https://img.shields.io/badge/1.5-Windows%20CPU-222222)](https://github.com/CBZ199671/PyEIDORS/releases/tag/v1.5.0)

**PyEIDORS** 是一套开源的 Python 电阻抗成像（EIT）工具。它能从电导率分布计算电极电压，也能用仿真或实测电压反演电导率分布。一代以 FEniCS 实现完整电极模型（CEM），结合 PyTorch 加速反演计算，支持 EIDORS 用户熟悉的绝对成像与差分成像流程。

## PyEIDORS 1.5 实测成像

<p align="center">
  <img src="pictures/pyeidors-1.5-round-549.png" alt="第 549 轮。下层和上层的二维电导率变化图，以及沿高度方向展开的五层伪三维重构。" width="1000" />
</p>

**第 549 轮。** 下层用 434 帧、上层用 405 帧分别重构。右侧在 `z = −1` 和 `z = 1` 保留这两个实测平面的结果，中间三层采用稳定的三邻域克里金插值。查看器支持切换“原始单元”。所有图共用一个电导率变化量 Δσ 色标。[测量数据与复现方法](examples/eithost/README.zh-CN.md)

**[下载 Windows CPU 版](https://github.com/CBZ199671/PyEIDORS/releases/download/v1.5.0/PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe)** · [EitHost 上位机](https://github.com/CBZ199671/EitHost/releases/download/v2.0.25-pyeidors.1.5.0/EitHost-2.0.25-PyEIDORS-1.5.0-Windows-x64-Setup.exe) · [中文手册](https://github.com/CBZ199671/PyEIDORS/releases/download/v1.5.0/PyEIDORS-1.5-Manual-zh.pdf) · [完整更新说明与全部附件](https://github.com/CBZ199671/PyEIDORS/releases/tag/v1.5.0#简体中文)

- **独立成像。** 打开 `PyEIDORS.exe`，选择中文，点击 **开始重构 → 查看结果** 即可体验上图。Windows CPU 版自带 Python 和数值库，无需另装 Docker 或 WSL。
- **接入 EitHost。** 在 **帮助 → PyEIDORS 使用指南 → 选择后端目录** 确认含 `pyeidors.backend.json` 的目录。[兼容性说明](docs/compatibility.zh-CN.md)
- **二次开发。** [独立 API](docs/API.zh-CN.md) 支持逐帧处理、双平面伪三维和独立三维求解。[三维示例](examples/api/volume_3d.py)使用仿真测量与四面体网格，与上图的双平面插值分开演示。

### 独立运行 1.5

使用仓库中的 839 帧公开测量复算两个平面，默认导出稳定伪三维场。命令行还会独立复算历史插值，核对论文归档数据。

```bash
uv venv --python 3.11
uv pip install -r requirements-eithost.txt .
uv run --no-project python examples/api/measurements.py --verify
uv run --no-project python examples/api/demo.py
```

从 `results/api-measurements/` 打开 SVG 结果，在 HDF5 中读取原始数组。若需历史五层结果，使用启动器的“复现旧插值”，或给 `measurements.py` 添加 `--archive-kriging --output results/historical`。旧模式会保留当时的插值伪影。[独立调用示例](examples/api/measurements.py) · [EitHost 接入](docs/eithost-1.5.zh-CN.md)

## 为什么使用 PyEIDORS

- **数值一致性。** 在同一算例下对照 PyEIDORS 和 MATLAB/EIDORS 的电导率重构结果与电压预测。
- **正逆问题建模。** 从生成网格、设计电极激励与测量模式，到求解正问题、计算雅可比矩阵和反演电导率，均有配套实现。
- **模块化设计。** 一代以 `EITSystem` 协调几何模型、正问题和逆问题求解器，研究者可以单独替换某个模块。
- **实验复现。** [原始研究脚本](scripts/)和[归档结果](results/)对应 [SoftwareX 论文](https://doi.org/10.1016/j.softx.2026.102704)。[1.5 实测示例](examples/eithost/README.zh-CN.md)另附数值参考场。

## 图集与验证

以下图表来自一代 FEniCS 和 PyTorch 工作流。[SoftwareX 软件论文](https://doi.org/10.1016/j.softx.2026.102704)介绍了模型、数据以及验证方法。

### 绝对成像与差分成像

<p align="center">
  <img src="pictures/Fig.%204.%20fig_absolute_vs_difference.png" alt="图 4　同一电导率模型的绝对成像与差分成像。" width="900" />
</p>

绝对成像根据边界电压估计电导率分布。差分成像估计相对于参考状态的电导率变化。[仿真算例](results/simulation_parity/run03_single_step/COMMAND.md)使用同一个目标模型和 208 个测量通道。

### Gauss–Newton 绝对成像

<p align="center">
  <img src="pictures/reconstruction_iterations.gif" alt="Gauss–Newton 绝对成像的逐次迭代动画。" width="600" />
</p>

动画展示了电导率估计随迭代逐步收敛的过程。在这个算例中，绝对成像的电压均方根误差为 **8.23 × 10⁻⁸ V**。

| 指标 | 绝对成像 | 差分成像 |
|---|---:|---:|
| RMSE (V) | 8.23×10⁻⁸ | 7.68×10⁻⁵ |
| MAE (V) | 5.59×10⁻⁸ | 6.43×10⁻⁵ |
| 最大绝对误差 (V) | 2.60×10⁻⁷ | 1.47×10⁻⁴ |
| 皮尔逊相关系数 | >0.9999 | 0.991 |
| 测量通道数 | 208 | 208 |

### 与 MATLAB/EIDORS 的仿真对照

<p align="center">
  <img src="pictures/Fig.%203.%20Simulation%20parity_combined.png" alt="图 3　目标真值、PyEIDORS 差分重构、EIDORS 原始结果与对齐结果以及电压对照。" width="900" />
</p>

(a) 为目标真值，(b) 为 PyEIDORS 单步差分成像，(c) 与 (d) 为 EIDORS 对齐前后的结果，(e) 为差分电压曲线。仿真电压由 PyEIDORS 正向模型生成，与该模型配套的反演方法具有模型一致性优势。网格离散、插值阶次及电极边界处理都会影响电压残差。本例用于检查数值一致性，不能直接作为不同平台重构精度的排名依据。

### 水槽实测

<p align="center">
  <img src="pictures/Fig.%205.%20compare_tank.png" alt="图 5　水槽测量的 PyEIDORS 与 EIDORS 重构对照。" width="900" />
</p>

(b)、(c) 为 PyEIDORS 结果，(d)、(e) 为经过对齐的 EIDORS 结果，(f)、(g) 为对齐前的原图。可查看[归一化电流](results/tank_final_results/difference_imaging_lam1.5/COMMAND.md)与[实际激励电流](results/tank_final_results/difference_imaging_physical_bg0008_lam0.9/COMMAND.md)两种设置的原始命令。

<details>
<summary>展开查看水槽实验 (b)–(e) 的正逆问题参数</summary>

| 类别 | 参数 | b | c | d | e |
|---|---|---:|---:|---:|---:|
| 正问题 | 背景电导率 (S/m) | 0.008 | 0.008 | 0.008 | 0.008 |
| 正问题 | 激励幅值 | 1.0 | 5e-5 | 1.0 | 5e-5 |
| 正问题 | 测量增益 | 10 | 10 | 10 | 10 |
| 正问题 | 接触阻抗 | 1e-6 | 1e-6 | 1e-6 | 1e-6 |
| 正问题 | 网格半径 | 0.025 | 0.025 | 0.025 | 0.025 |
| 正问题 | 电极数 | 16 | 16 | 16 | 16 |
| 正问题 | 节点数与单元数 | 1976 & 3806 | 1976 & 3806 | 1122 & 2130 | 1122 & 2130 |
| 逆问题 | 正则化系数 λ | 1.5 | 0.9 | 1.5 | 0.9 |
| 逆问题 | 正则化类型 | NOSER | NOSER | NOSER | NOSER |

</details>

### 生物阻抗成像与玉米茎秆

<p align="center">
  <img src="pictures/Fig.%206.%20corn_stem_reconstruction.png" alt="图 6　玉米茎秆截面生物阻抗重构。" width="900" />
</p>

玉米茎秆截面的电导率分布具有空间差异。[原始运行命令](results/corn_stem_imaging/difference/COMMAND.md)记录了数据文件、背景电导率和正则化系数。

## 系统架构

<p align="center">
  <img src="pictures/Fig.%201.%20pyeidors_architecture.png" alt="图 1　PyEIDORS 一代的 FEniCS 与 PyTorch 模块。" width="900" />
</p>

<p align="center">
  <img src="pictures/Fig.%202.%20Functional%20Workflow.png" alt="图 2　从网格准备、正向求解和反演到可视化的完整工作流。" width="900" />
</p>

| 组件 | 用途 |
| --- | --- |
| [几何与网格](src/pyeidors/geometry/) | 使用 Gmsh 生成网格，用 meshio 导入并缓存网格。 |
| [正问题](src/pyeidors/forward/eit_forward_model.py) | 使用 FEniCS 求解完整电极模型。 |
| [逆问题](src/pyeidors/inverse/) | 支持自适应 Gauss–Newton、EIDORS 风格的单步差分成像及稀疏贝叶斯学习。 |
| [可视化](src/pyeidors/visualization/) | 查看网格、电导率、测量误差与收敛曲线。 |
| [1.5 CPU 算子](src/pyeidors/api/) | 独立重构单帧或时序，组合两个已对齐的平面。 |

## 性能基准

一代的热启动测试比较了单步差分成像的两种求解方式。参数空间中，每个单元对应一个未知数，需要求解 n × n 系统。使用 Woodbury 恒等式后，可将线性系统缩小为 m × m，其中 m 是测量通道数，典型值为 208。

```text
(JᵀJ + λR) δ = Jᵀd
(J R⁻¹ Jᵀ + λI) y = d,    δ = R⁻¹ Jᵀ y
```

NOSER 的 R 为对角矩阵，其逆可逐元素计算。网格细化参数为 12 时，两种方法的 δ 相对差为 8.66 × 10⁻⁹，均方根误差均为 0.4503，电压预测相对差为 5.10 × 10⁻¹⁰。

| 单元数 | 参数空间 (s) | 测量空间 (s) | 加速比 |
|---:|---:|---:|---:|
| 2,650 | 1.873 | 1.336 | **1.40×** |
| 5,702 | 5.848 | 2.356 | **2.48×** |
| 10,584 | 20.722 | 4.003 | **5.18×** |
| 14,650 | 46.465 | 5.313 | **8.74×** |
| 18,474 | 85.128 | 7.082 | **12.02×** |

<p align="center">
  <img src="pictures/benchmark_difference_runtime.png" alt="一代参数空间单步差分成像耗时。" width="900" />
</p>

<p align="center">
  <img src="pictures/benchmark_difference_runtime_measurement_6_24.png" alt="一代测量空间单步差分成像耗时。" width="900" />
</p>

<p align="center">
  <img src="pictures/benchmark_difference_runtime_eidors.png" alt="MATLAB/EIDORS 冷启动与缓存状态下的单步差分成像耗时。" width="900" />
</p>

EIDORS 的耗时会受到缓存状态影响，比较时需要匹配初始化和缓存条件。上表是一代基准结果。[1.5 同网格 CPU 对照](examples/benchmark/README.zh-CN.md)分别报告了正向电压、雅可比和逆问题的耗时。

```bash
python scripts/benchmarks/benchmark_difference_runtime.py --refinements 12 --compare-solvers --single-step-space measurement
```

## 一代快速开始

用主分支运行一代研究脚本。完整一代环境基于 FEniCS、CUQIpy 和 PyTorch，Windows 可通过 Docker Desktop 的 Linux 容器运行。1.5 的 Windows CPU 安装包可直接运行，安装与调用见本页上方。

在 Bash 中从准备存放仓库的位置执行。命令将当前项目目录挂载到容器的 `/root/shared`，并使用[运行配置](docker/runtime.env)中固定的一代镜像。

```bash
git clone https://github.com/CBZ199671/PyEIDORS.git
cd PyEIDORS
docker run --rm -it -v "$(pwd):/root/shared" -w /root/shared ghcr.io/cbz199671/pyeidors-env@sha256:962918716c328862a955fd1e84d14d64773149fca107be48ca391c5d5e393c68 bash
```

在容器内从仓库根目录运行仿真算例。需要 NVIDIA GPU 的示例，请在支持 GPU 的 Docker 环境中为 `docker run` 加上 `--gpus all`。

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

## 实验脚本与文档

运行结果会写入 `results/local-*` 子目录，便于同[一代归档结果](results/)对照。使用 `--eidors-csv` 可引入 EIDORS 电压数据，文件约定见[交换说明](docs/EIDORS_PYEIDORS_INTEROP.md)。

<details>
<summary>水槽实测差分成像</summary>

```bash
python scripts/run_single_step_diff_realdata.py \
  --csv data/measurements/tank/2025-11-14-22-18-02_1_10.00_50uA_3000Hz.csv \
  --background-sigma 0.008 \
  --lambda 0.9 \
  --pattern-amplitude 5e-05 \
  --output results/local-tank
```

[原始实验命令](results/tank_final_results/difference_imaging_physical_bg0008_lam0.9/COMMAND.md)

</details>

<details>
<summary>玉米茎秆差分成像</summary>

```bash
python scripts/run_single_step_diff_realdata.py \
  --csv data/measurements/EIT_DEV_Test/2025-09-23-00-01-56_10_10.00_100uA_2000Hz.csv \
  --background-sigma 0.15 \
  --lambda 0.5 \
  --transparent \
  --step-size-calibration \
  --output results/local-corn
```

[原始实验命令](results/corn_stem_imaging/difference/COMMAND.md)

</details>

<details>
<summary>稀疏贝叶斯重构（GPU 实验配置）</summary>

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

[原始实验命令](results/tank_final_results/sparse_bayesian_physical_bg0008_v1_0/COMMAND.md)

</details>

### 数据、可视化与测试

- [数据格式](docs/MEASUREMENT_DATA_SPEC.md)与[电极方向](docs/ELECTRODE_Y_AXIS_POSITIONING.md)说明了如何准备测量矩阵及元数据。`create_synthetic_data` 可设置噪声和目标属性。
- [基础示例](examples/basic_usage.py)、[完整系统测试](tests/unit/test_complete_eit_system.py)和[网格测试](tests/unit/test_optimized_mesh_generator.py)展示了一代模块的初始化、网格及电极验证。
- [目录说明](FILE_ORGANIZATION.md) · [Docker 与本地构建](docs/DOCKER.zh-CN.md) · [1.5 的构建步骤](packaging/windows/README.zh-CN.md) · [一代原始介绍](https://github.com/CBZ199671/PyEIDORS/blob/a62f8da04f18894ca3bef86f887bc80991b026c1/README.md)
- [实测数据集](https://doi.org/10.17632/jpmshx9kkh.2) · [开源许可](LICENSE) · [第三方说明](THIRD_PARTY_NOTICES.md)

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
