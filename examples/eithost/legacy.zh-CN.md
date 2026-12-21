# 一代 3,806 单元网格对照

[English](legacy.md)

使用 2,650 单元与完整时序重建归档场，请看[论文模式](README.zh-CN.md)。以下命令用于一代静态对照。

本例给出一个可独立计算的双平面实验。每层输入为同一轮的 208 个参考电压幅值、208 个目标电压幅值和 208 个通道权重。先在公开一代网格上做两次二维完整电极模型（CEM）差分反演，再对两个参数场做质量感知各向异性泛克里金插值。所有求解在 CPU 上完成。

**适用范围**　复现包验证一代网格上的计算方法。它不需要未公开的 PyEIDORS 二代代码、模型、缓存或已重构图像。原图使用二代的 2,650 单元网格与时序处理，本例使用公开一代的 3,806 单元网格，关闭动态滤波，数值基准是公开一代的独立 FEniCS 结果。重算结果不能当作二代原图的逐单元副本。伪三维仅在两层之间插值，没有跨层电压观测。

## 先复算第 549 轮

解压完整目录。在含 `pyeidors.backend.json` 的项目根目录打开终端。Windows 便携版可使用包内 CPU 环境。使用源码时启动 Docker Desktop 并切换到 Linux 容器，或使用 Linux Docker Engine。脚本可使用 1.5 轻量镜像或缓存的一代镜像。与原 FEniCS 场的数值比对可在上述任一环境完成。

**Windows PowerShell**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1
```

**Linux / 已启用 Docker 集成的 WSL2**

```bash
bash examples/eithost/run.sh
```

终端最后出现 `PASS` 表示数值检查通过。计算完成后双击本次生成的 `results/eithost-1.5/index.html`。在“分层视图”拖动可旋转，选择切片后可悬停查看各单元数值。“相对方差”用于显示插值模型的不确定性。发行 ZIP 的 `preview/index.html` 展示论文模式的计算结果。

**本机 Python 可选路线**　在 Linux / WSL2 项目根目录运行以下命令。仅依赖 NumPy、SciPy 和 h5py，支持 Python 3.10–3.12。已有 uv 时使用项目内的 `.venv`。

```bash
bash scripts/install-eithost.sh cpu
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/eithost/reproduce.py --output results/eithost-1.5
```

## 如何核对

随包的两份小型 HDF5 文件仅含本例需要的测量输入和帧标识。来源为 [EitHost v2.0.25 公开归档](https://doi.org/10.17632/jpmshx9kkh.2) 的图 6D 案例，来源路径见 `examples/eithost/case/case.json`。采集时刻按 UTC 保存。

| 第 549 轮 | 下层 EIT-01 | 上层 EIT-02 |
|---|---:|---:|
| 采集时间（2026-09-20） | 09:38:07.9609422 | 09:38:08.1249504 |
| 参考代次 | 2 | 2 |
| 最小 Δσ | −0.00916108 | −0.00574915 |
| 最大 Δσ | 0.00223714 | 0.00395630 |
| 非线性正向加权残差比 | 0.717876 | 0.742010 |
| 零差分对照最大绝对值 | 0 | 0 |

上下两层采样相差 164.0082 ms。脚本完成两个平面的反演和插值后，才打开 `v1_reference.npz`，用一代 v1.1.0 的 FEniCS 参考结果核对坐标、连接关系和两层全部单元。容差为绝对 10⁻⁹、相对 10⁻⁶。两端的反演值须逐项保持不变，方差须有限且在 [0,1] 内。任何检查失败都返回非零退出码。参考场首次计算时使用的开源版本和容器已记录在 `case.json`。

| 计算输出 | 用途 |
|---|---|
| `index.html` | 无需联网的可视化，双平面时提供旋转、选层、相对方差和单元读数 |
| `report.json` | 输入身份、时间、版本、数值误差、正向残差、核函数和插值参数 |
| `lower/upper.request.json`、`lower/upper.result.h5` | 每层各一份可重放的二维请求和 EitHost 格式结果。单层用 `single` 前缀 |
| `pseudo3d.request.h5`、`pseudo3d.result.h5` | 双层输入、各高度插值均值和相对方差 |
| `volume.xdmf` 和 `volume.h5` | 两个文件放在一起，在 ParaView 打开 XDMF，选择单元字段 `delta_sigma` 或 `relative_variance` |

默认采用 5 层、归一化高度 2、8 个邻点。对应 45,672 个四面体。与新版 3 邻点配置比较时，PowerShell 可追加 `-Neighbors 3 -OutputDirectory .\results\three`，Bash 可用 `OUTPUT_DIR=results/three bash examples/eithost/run.sh --neighbors 3`。默认色标关于零对称。模型相对值没有经过物理电导率标定。端面插值方差按定义为零，测量误差依然存在。

## 重算归档中的其他数据

解压后指定含 `runs` 的目录。只读指定的 HDF5 分片。仅指定归档根目录时，读取 `case.json` 记录的两个原始分片，执行同一组第 549 轮核对。输出目录请与原始数据分开，不同计算请使用不同的输出目录。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -ArchiveData D:\EIT\Data -OutputDirectory .\results\from-archive
```

```bash
OUTPUT_DIR=results/from-archive bash examples/eithost/run.sh --archive /path/to/Data
```

任选一层可使用随包小样验证单层入口。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -ArchiveData .\examples\eithost\case -Single lower.h5 -Block 549 -OutputDirectory .\results\one-plane
```

```bash
OUTPUT_DIR=results/one-plane bash examples/eithost/run.sh --archive examples/eithost/case --single lower.h5 --block 549
```

重算其他实测双层帧时，把下面两个路径换成相对于 `Data` 的实际分片路径。块号为全局轮次。Windows 使用同名参数 `-Lower`、`-Upper`、`-Block`、`-ArchiveData`。

```bash
OUTPUT_DIR=results/another-pair bash examples/eithost/run.sh --archive /path/to/Data \
  --lower runs/.../derived/derived_shard_000000.h5 \
  --upper runs/.../derived/derived_shard_000000.h5 --block 549
```

自选双层必须携带两份 `demod/time_division_json`，同一会话、同一轮次和同一分时方案，时隙依次为 0、1，且满足时间和质量门限。小样省略该标记，只允许在默认案例中凭固定运行 ID 和参考代次核对这一对。单层不要求分时标记。自选帧仅做结构、零差分与数值检查，不套用第 549 轮参考场。

本入口从已处理的 `input/*_208` 开始，读取幅值与权重。只有原始 ADC 的实验须先用 EitHost 完成解调、参考选择与通道质量处理。要保持连续 Kalman 状态或直接处理复相量，请按项目中的 `docs/eithost-1.5.zh-CN.md` 对接上位机。

## 许可与引用

PyEIDORS 源代码沿用根目录的 MIT 许可。随附数据的许可见 `examples/eithost/case/EitHost-LICENSE.txt`。引用原始数据时保留 DOI、运行 ID 和版本号。使用一代软件方法时请引用 [PyEIDORS 软件论文](https://doi.org/10.1016/j.softx.2026.102704)。
