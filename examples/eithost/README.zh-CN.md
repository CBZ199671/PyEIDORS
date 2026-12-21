# PyEIDORS 1.5 · EitHost 实测双平面重构

[English](README.md)

[独立 Python / JSON 开发接口](../../docs/API.zh-CN.md) · [EitHost 配置与协议](../../docs/eithost-1.5.zh-CN.md) · [一代 3,806 单元对照](legacy.zh-CN.md)

使用测量电压独立重算 EitHost 图 6D 第 549 轮对应的两幅二维场和五层伪三维场。Windows 便携版自带计算环境，源码也可使用 Docker 或项目内的 Python 环境。无需下载 PyEIDORS 二代、准备 GPU 或连接采集设备。

[图解技术手册](../../docs/manual.zh-CN.html#results) · [一键 API 示例](../../docs/API.zh-CN.md#一次运行所有示例) · [跨版本连接](../../docs/compatibility.zh-CN.md)

## 运行

**Windows 便携版**　先完整解压，在可写目录中双击 `PyEIDORS.exe`，选择「开始重构」和「查看结果」。默认离线计算 839 帧，生成上下两个二维场及五层伪三维场。每次运行分别保存在 `results` 下，也可更改输出目录。更多说明见[使用指南](../../docs/start.html?lang=zh)。

**源码与命令行**　在含 `pyeidors.backend.json` 的项目根目录打开终端。Windows 源码包也可以双击 `Start-PyEIDORS.cmd`。PowerShell 自动优先使用包内 Windows CPU 环境，可追加 `-Runtime Docker` 强制走容器。Docker 脚本优先使用已安装的轻量镜像或包内离线镜像，也能复用一代缓存。全新安装且缺少离线镜像时，首次联网构建轻量镜像。计算容器禁用网络。

**Windows PowerShell，使用源码时需将 Docker Desktop 切换到 Linux 容器**

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -Paper
```

**Linux 或 WSL2，Docker Engine 已就绪**

```bash
bash examples/eithost/run.sh --paper
```

使用命令行时，成功后终端输出 `PASS`。打开 `results/paper-1.5/index.html` 可查看上下层、旋转分层视图、切换高度和读取单元值。发行 ZIP 里的 `preview/index.html` 可离线查看，计算程序不会读取预览。省略 `-Paper` 或 `--paper` 将执行单帧一代 FEniCS 对照，输出到 `results/eithost-1.5`。

**轻量 CPU 方式**　在 Linux 或 WSL2 项目根目录执行。Python 推荐 3.11，安装脚本优先使用 uv，并仅写入项目环境。

```bash
bash scripts/install-eithost.sh cpu
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/eithost/reproduce.py --paper --output results/paper-1.5
```

## 更换输入或计算范围

| 目的 | PowerShell 追加参数 | Bash 追加参数 |
|---|---|---|
| 只算下层二维 | `-Plane lower` | `--plane lower` |
| 只算上层二维 | `-Plane upper` | `--plane upper` |
| 从各自参考起点算到第 500 轮 | `-Block 500` | `--block 500` |
| 不打开任何参考场 | `-NoReference` | `--no-reference` |
| 直接读解压后的实验 Data | `-ArchiveData D:\EIT\Data` | `--archive /path/to/Data` |
| 改显示参数 | `-Neighbors 3 -Layers 7` | `--neighbors 3 --layers 7` |
| 复现历史八邻域插值 | `-ArchiveKriging` | `--archive-kriging` |

表中均保留 `-Paper` 或 `--paper`。指定独立输出目录可用 `-OutputDirectory .\results\experiment`，Bash 在命令前设置 `OUTPUT_DIR=results/experiment`。同目录的同名结果会被更新。单层支持下层 116–549、上层 145–549，双层支持 145–549 中时间与质量合格的配对。只有第 549 轮携带独立参考场。修改显示参数后仍可检查二维结果，报告会标明实际验证范围。

`-ArchiveData` 指向包含 `runs` 的目录。[case.json](case/case.json) 定位这两组数据。脚本只读指定区间的 `input/reference_voltage_208`、`target_voltage_208`、`measurement_weight_208` 和帧标识。三组数组已经过 EitHost 解调、参考选择、质量处理和居中等待。只有原始 ADC 的实验需要先由 EitHost 预处理。自选实验可直接使用下方的 Python 接口或上位机。

## 如何核对

- `case/paper_inputs.h5` 只包含实测输入和身份、时序信息。两层参考各自在该时段保持不变，按层各存一份。层内按时间递增，两个会话分别初始化。单独取第 549 帧会得到另一幅未滤波的二维图。
- `eit_meshes/eithost_2650.npz` 只有归档中 1,398 个节点坐标和 2,650 个三角形的有序连接关系。程序按电极弧段重新组装有限元模型和雅可比。
- `case/paper_reference.h5` 只用于验证。程序先重建所有请求的平面和中间层，然后读取对应参考场。使用 `--no-reference` 时可以完全移除此文件。此参数保留反演所需的参考电压。
- 对照原始分片时，前述参考场直接取自归档的 `reconstruction` 和 `pseudo3d` 组。对应原始文件位置及配对记录 ID 见 [paper_case.py](paper_case.py)。若解压的版本只有测量输入，可用 `--no-reference`。
- 如需从含完整历史和伪三维分片的原始目录再制作这些样本，在轻量 CPU 环境运行 `.venv/bin/python examples/eithost/paper_case.py --archive /path/to/Data --output results/excerpts`。使用新的输出目录，源归档保持只读。

| 第 549 轮核验结果 | 下层 EIT-01 | 上层 EIT-02 |
|---|---:|---:|
| 起始轮次与更新次数 | 116，434 次 | 145，405 次 |
| 未滤波 σ 最大绝对误差 | 2.44×10⁻¹⁵ | 2.89×10⁻¹⁵ |
| 滤波 σ 最大绝对误差 | 2.22×10⁻¹⁵ | 2.66×10⁻¹⁵ |
| 平均 Kalman 增益 | 0.348412323 | 0.344503796 |
| 由拟合结果计算的质量分数 | 0.779401305 | 0.779401305 |

默认 5 层、每层 3 个邻域点，z 为 −1 至 1。上下两端逐项保留二维场，中间三层为稳定克里金估计。第 549 轮 z = 0 处，共边单元差的均方根由约 0.005818 降至 0.001168，三个中间层触发局部极值截断的单元由 2,487 个降至 0 个。这是着色前的数值检查，不能据此推断真实空间精度。

默认归档核对覆盖独立二维场。勾选“复现旧插值”，或在 `--paper` 后添加 `--archive-kriging`，可逐项对照历史五层值。保持默认层数与高度时，13,250 个值的最大绝对误差约为 1.03×10⁻¹³，相对方差约为 5.39×10⁻¹²。历史插值可能重现斑点。

| 输出文件 | 内容 |
|---|---|
| `lower.result.h5` 和 `upper.result.h5` | 各自最后一轮的静态与滤波场、预测与实测电压差、接触雅可比、滤波诊断和网格索引 |
| `pseudo3d.request.h5`、`pseudo3d.result.h5` | 可单独重放的伪三维请求、逐层电导率和相对方差 |
| `volume.xdmf`、`volume.h5` | 同目录放置，用 ParaView 打开 XDMF。31,800 个四面体用于显示，相邻层的均值写入体单元，原始面场另外保存 |
| `index.html`、`report.json` | 交互预览及输入来源、算法参数、误差和实际核对范围 |

网页默认将单元值按面积投影到节点，再做重心插值。“归档色标 σ”采用会话色标，“Δσ”显示相对单位背景的变化量。切换“原始单元”可查看分片常数场，悬停读数和极值始终保留单元原值。ParaView 中可选连续节点场 `display_delta_sigma` 或定量单元场。

## 在其他程序中复用

下面的示例在项目根目录、`PYTHONPATH=src` 环境中运行。输入可换为同一配置的 208 通道测量序列。为每一设备和参考代次分配稳定而独立的标识。更换参考电压时更换标识或显式传入 `dynamic_kalman_reset`。上位机实时采集时由 EitHost 负责分时、时戳和两层质量计算。

```python
import h5py
import numpy as np
from pyeidors.eithost import Interpolator, Reconstructor

solver = Reconstructor(paper=True)
kriging = Interpolator()
planes = []
with h5py.File("examples/eithost/case/paper_inputs.h5") as data:
    for label in ("lower", "upper"):
        g = data[label]
        ref = g["reference"][:]
        for step, target, w in zip(g["block"][:], g["target"][:], g["weights"][:]):
            frame = solver.reconstruct({
                "reference_frame": {"real": ref},
                "target_frame": {"real": target},
                "metadata": {
                    "set_label": label, "block_number": int(step),
                    "measurement_weights": w, "lambda_eff": 0.01,
                    "dynamic_kalman_enabled": True, "dynamic_kalman_mode": "fast_image",
                    "dynamic_kalman_session_id": label,
                    "dynamic_kalman_fingerprint": "reference-2",
                },
            })
        planes.append(frame.arrays["conductivity"])

# Replace these two example scores with the quality estimates for your frames.
volume = kriging.interpolate(
    frame.arrays["node_coords"], frame.arrays["cell_connectivity"],
    np.stack(planes), [-1, 1], np.linspace(-1, 1, 5), [0.779401305, 0.779401305],
)
print(volume.display_layer_values.shape, volume.relative_variance.shape)
```

[完整示例](paper.py) 每次根据拟合结果计算质量分数。直接使用 `Interpolator` 时，调用方应确保两个来源的节点、单元顺序、参数实体、背景尺度和高度方向一致。算子默认保留最近的网格与多组权重，流式处理时复用实例。

## 来源和许可

测量摘录与配对数据来自 [EitHost v2.0.25 实验数据](https://doi.org/10.17632/jpmshx9kkh.2) 所对应的采集。上位机对照使用[公开版 EitHost](https://github.com/CBZ199671/EitHost/tree/f16d38cc53fd127a49859b3e3adf2f064e61509f)。拟合质量分支依据该版本 `EcdCwrImageQualityEstimator` 的公开系数实现。随包提供 [EitHost 许可](case/EitHost-LICENSE.txt) 和 [PyEIDORS 许可](../../LICENSE)。如用于论文，请保留数据 DOI、采集 ID、重构参数和软件版本并引用 [PyEIDORS 软件论文](https://doi.org/10.1016/j.softx.2026.102704)。
