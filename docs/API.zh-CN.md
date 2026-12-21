# PyEIDORS 1.5 · Python 与 JSON 接口

[English](API.md)

[实测数据](../examples/api/measurements.py) · [模拟二维](../examples/api/simulated_2d.py) · [模拟三维](../examples/api/volume_3d.py) · [EitHost 对接](eithost-1.5.zh-CN.md)

## 选择运行环境

以下命令都在解压后含有 `pyeidors.backend.json` 的目录执行。独立调用无需 EitHost、WSL、Docker 或显卡。

| 使用场景 | 操作 |
|---|---|
| Windows 便携版 | 在 PowerShell 执行 `.\runtime\win64\python.exe .\examples\api\measurements.py --verify`。包内 Python 与系统 Python 隔离 |
| Python 3.10–3.12 项目 | 在项目虚拟环境执行 `python -m pip install ./sdk/pyeidors-1.5.0-py3-none-any.whl`，也可以用 `uv pip install ./sdk/pyeidors-1.5.0-py3-none-any.whl` |
| 单独下载 wheel | 把上条命令中的路径换为实际文件路径。网格已随 wheel 安装。实测数据随源码和 Windows 包分发 |
| 从 Git 源码开发 | 在项目根目录执行 `uv pip install -e .`，或在虚拟环境执行 `python -m pip install -e .` |

轻量接口使用 NumPy、SciPy、h5py。验证组合为 Python 3.11.14、NumPy 1.26.4、SciPy 1.12.0、h5py 3.11.0。原一代的 FEniCS、PyTorch、CUQIpy 工作流沿用开发镜像。旧绘图、表格和 YAML 依赖归入 `classic` 可选依赖。首次安装 wheel 需要能获取上述三个数值依赖，Windows 便携包可离线运行。

## 一次运行所有示例

Windows 用户可以在 `PyEIDORS.exe` 中点 **开发示例 → 查看结果**，也可双击根目录 `Run-Demos.cmd`。只用随包的示例输入。若当前已在启动器里选了自有 Data 目录，开发示例也不会读取它。源代码或 wheel 用户需同时取得项目的 `examples` 目录。

```powershell
.\runtime\win64\python.exe -B .\examples\api\demo.py
```

```bash
python examples/api/demo.py
```

命令从当前工作目录创建 `results/demo-时间戳/`。可通过 `--output` 指定一个不存在的新目录，通过 `--open` 在完成后打开浏览器。运行失败以退出码和终端输出为准，所有步骤成功后才会生成 `index.html`。页面离线工作，可切换中英文并拖动滑块查看三维切面。数值摘要在 `summary.json`，各项输出位于该目录的 `results/` 下。

| 想改什么 | 可运行文件 | 关键输出 |
|---|---|---|
| 参考、目标、权重和滤波历史 | [measurements.py](../examples/api/measurements.py) | `api-measurements/layers.h5`，两层实测反演与五层显示，比对容差为 10⁻⁹ |
| 单路持续更新或更换参考 | [stream.py](../examples/api/stream.py) | `api-stream/last.h5`，同一组六帧的逐帧与批量末帧一致 |
| 几何位置、扰动、跨语言输入 | [simulated_2d.py](../examples/api/simulated_2d.py) | `api-synthetic/lower.json`，每帧 208 通道 |
| 独立体网格、双环通道与正则化 | [volume_3d.py](../examples/api/volume_3d.py) | `api-3d/model.npz`、`reconstruction.h5` 和 `reconstruction.vtu` |
| 批处理及失败返回 | [demo.py](../examples/api/demo.py) | 将下层 JSON 送入标准输入，输出 `api-cli.h5` |

下面的独立脚本可直接在项目根目录运行。它们使用固定的 `results/api-*` 路径，再次执行会更新其中的同名文件。只想保留多次试验时使用上面的一键入口。

## 导出的 HDF5 怎么读

```python
import h5py

with h5py.File("results/api-measurements/layers.h5", "r") as f:
    z = f["display_z"][:]
    values = f["display_layer_values"][:]
    variance = f["relative_variance"][:]
    print(z, values.shape, variance.shape)
```

此段假定已从根目录单独运行 `measurements.py`。若使用一键示例，在对应 `demo-时间戳` 目录中执行。API 导出的公共网格字段为 `node_coords` 与 `cell_connectivity`，参数在属性 `metadata_json`。二维和三维单帧另有 `conductivity`、`raw_conductivity`、`conductivity_change`、`measured` 和 `simulated`。字段定义适用于 `Image.save` 与 `LayeredImage.save`。完整 EitHost 的归档及常驻通信各有自己的格式。

## 从电压到图像

```python
from pyeidors.api import Solver2D, reconstruct_pseudo3d

solver = Solver2D()
lower = solver.reconstruct(ref_lower, target_lower, weights=w_lower)
upper = solver.reconstruct(ref_upper, target_upper, weights=w_upper)
volume = reconstruct_pseudo3d(lower, upper, layers=5)

print(lower.change.shape, volume.values.shape)
lower.save("out/lower.svg")
volume.save("out/planes.h5")
volume.save("out/display.vtu")
```

上面的 `ref_*`、`target_*` 和 `w_*` 由调用者提供。没有质量权重时省略 `weights`。若从零开始，可直接运行这三个完整示例。

```bash
python examples/api/simulated_2d.py
python examples/api/measurements.py --verify
python examples/api/volume_3d.py
```

| 入口 | 输入 | 返回 |
|---|---|---|
| `Solver2D.forward` 或 `forward_2d` | 背景标量或每个三角形的电导率 | 208 个电压 |
| `Solver2D.jacobian` | 单位背景，可选 `contact=True` | 208 × 单元数或 208 × 16 的灵敏度矩阵 |
| `Solver2D.reconstruct` 或 `reconstruct_2d` | 参考、目标、可选权重 | 一幅 `Image` |
| `Solver2D.iter_sequence` | 固定参考、时序目标、可选轮次和权重 | 逐帧生成 `Image` |
| `Solver2D.reconstruct_sequence` | 同上 | 最后一幅滤波后的 `Image` |
| `reconstruct_pseudo3d` | 同一网格上的两幅实数二维图 | `LayeredImage`，含层值、高度和相对方差 |
| `interpolate_pseudo3d` | 节点、三角形、两层实数单元场 | `LayeredImage` |
| `Solver3D.forward` 与 `Solver3D.jacobian` | 四面体模型与有符号测量方案 | 模拟电压与体单元灵敏度 |
| `Solver3D.reconstruct` 或 `reconstruct_3d` | 三维模型、参考和目标实数电压 | 四面体单元上的 `Image` |

### 二维输入约定

- 16 电极，相邻激励和相邻测量，跳过电流电极，每次 13 个观测。支持 `(208,)` 或 `(16, 13)`，后者逐行展开。读取 `solver.channels` 可获得每一行的零基电极序号 `[I+, I−, V+, V−]`，首行为 `[1, 0, 2, 3]`。接线次序或极性不同需先映射。电压应已完成解调、参考选择、增益校正并对应单位激励。原始 ADC 采样需先预处理。
- 默认 `mesh="eithost"` 为固定尺寸 0.08、1,398 节点、2,650 三角形的归一化圆盘。选 `mesh="v1"` 时默认使用一代 3,806 单元网格，并支持调整 `mesh_size`。显示节点归一化到单位半径，电导率以单位背景表示。
- `mode="amplitude"` 接收已计算的幅值。`"signed"` 接收有符号实部。`"complex"` 接收复数相量，可设 `precision="complex64"` 或 `"complex128"`。实数路线会拒绝复数输入。权重范围为 0 到 1，0 表示剔除，至少保留一个通道。
- `method` 可选 `"noser"`、`"laplace"` 或 `"curvature"`。论文网格 NOSER 默认 `alpha=0.01`。默认差分方向是目标减参考，可以通过 `orientation="reference_minus_target"` 改变。调用 `forward` 可给出 `contact` 为标量或 16 个阻抗，用于模拟。二维反演使用所选模型的固定接触阻抗。
- `Image.nodes` 为节点坐标，`cells` 是零基连接数组，`centers` 为单元中心。`conductivity` 是背景加变化量，`change` 是变化量，`raw_conductivity` 是滤波前结果。`measured` 和 `simulated` 是测量与线性预测的电压差。`metadata` 记录参数和动态诊断。

### 独立时序与批处理

```python
import h5py
from pyeidors.api import Solver2D, Pseudo3D

solver = Solver2D(alpha=0.01, kalman="fast_image", process_noise=0.05)
images = []
with h5py.File("examples/eithost/case/paper_inputs.h5", "r") as f:
    for label in ("lower", "upper"):
        g = f[label]
        images.append(solver.reconstruct_sequence(
            g["reference"][:], g["target"][:], weights=g["weights"][:],
            blocks=g["block"][:], stream=label,
        ))
display = Pseudo3D()
volume = display.reconstruct(*images, layers=5)
print(volume.values.shape, volume.relative_variance.shape)
```

单帧 `reconstruct` 默认静态。实时处理可用 `solver.reconstruct(ref, target, stream="lower", block=116)`。同一流的轮次严格递增，省略轮次会自动递增。更换参考时传 `reset=True` 或调用 `solver.reset("lower")`。最多同时维护 32 个独立流。每个实例按序调用。多个独立采集进程各自创建实例。

序列目标支持 `(F,208)` 或 `(F,16,13)`，权重可固定或逐帧提供。两种序列方法默认以新序列开始，分块续算时设 `reset=False`。`iter_sequence` 每帧提交状态，`reconstruct_sequence` 在整批失败时回滚。第 549 轮的例子分别需要下层 434 帧、上层 405 帧。单独取最后一帧会失去滤波历史。

### 伪三维

直接提供两个实数单元场时可以跳过反演。

```python
import numpy as np
from pyeidors.api import interpolate_pseudo3d

volume = interpolate_pseudo3d(
    lower.nodes, lower.cells, np.stack([lower.change, upper.change]),
    source_z=(-1, 1), display_z=[-1, -0.4, 0.0, 0.5, 1],
    quality=[lower.quality, upper.quality],
)
xyz, tetrahedra, values, variance = volume.as_tetrahedra()
```

- `reconstruct_pseudo3d` 默认插值 `conductivity`，可改用 `field="change"`。它核对两个来源的坐标、连接顺序、背景和输入模式。调用者负责时间配对和几何对齐。复数图请先明确选择实部、虚部或幅值，再用数组接口。
- `source_z` 与节点使用一致的坐标尺度，按下层、上层排序。可指定均匀层数 `layers` 或给出严格递增且包含两端的 `display_z`。默认 5 层，3 邻点，`spatial_range=2.5`、`axial_range=1.0`。实时显示建议复用 `Pseudo3D`，缓存网格和插值系数。
- `values` 和 `relative_variance` 形状均为 `(层数, 单元数)`。两端保持输入且方差为零。相对方差描述插值模型的不确定性。中间层没有跨层观测。调用 `as_tetrahedra()` 生成显示体网格及相邻层中点值，二维平面原值保存在 HDF5 中。

### 选择插值和显示方式

默认 `Pseudo3D()` 与 EitHost 同用稳定三邻域。`Pseudo3D(neighbors=8)` 采用经半正定投影修正的宽邻域。使用第 549 轮的实测时序对照旧论文时，显式选择 `Pseudo3D(interpolation_mode="archive")`。旧算法保留原有的八邻域图距离和方差公式，可能产生中间层斑点。切换模式不改变上下端面。`measurements.py --verify` 另算历史场核对归档，默认导出稳定场。加 `--archive-kriging` 可导出历史场，请另选输出目录。

JSON 的 `pseudo3d` 请求在 `display` 中设置 `interpolation_mode`，`interpolate` 请求在 `options` 中设置。worker 的 HDF5 请求用 `config_json`，日常调用无需添加新字段。结果元数据里的 `interpolation_mode`、`neighborhood_size`、`max_abs_weight` 与 `guarded_values` 分别记录模式、邻域数、最大权重绝对值与极值截断次数。

```python
from pyeidors.api import project_cells_to_nodes
nodal = project_cells_to_nodes(volume.nodes, volume.cells, volume.values)
print(nodal.shape, volume.metadata["interpolation_mode"])
```

该函数接受形状为 `(单元数,)` 或 `(层数, 单元数)` 的实数或复数场，按三角形面积或四面体体积加权。SVG 使用节点间连续插值，VTU 的 `PointData` 额外保存 `display_*` 字段。定量分析使用原始 HDF5 数组或 VTU 的 `CellData`。

### 真实三维 CEM

```python
import numpy as np
from pyeidors.api import Solver3D

s = Solver3D.cylinder(electrodes_per_ring=8)
ref = s.forward()
inclusion = np.linalg.norm(s.centers - [0.48, 0.18, -0.39], axis=1) < 0.32
target = s.forward(1 + 0.1 * inclusion)
image = s.reconstruct(ref, target, alpha=0.01)
image.save("out/reconstruction.vtu")
```

这是双环合成试验，含跨环激励和测量。使用自己的三维系统时，显式提供匹配的几何与通道顺序。

```python
s = Solver3D(nodes, tetrahedra, electrode_faces, electrode_ids, channels,
             contact_impedance=z_contact, current=drive_current, background=sigma0)
result = s.reconstruct(reference, target, weights=channel_weights, alpha=0.01)
```

| 参数 | 约定 |
|---|---|
| `nodes` 与 `tetrahedra` | `(N,3)` 坐标与 `(T,4)` 零基体单元。输入连通、无重叠的有效实体网格 |
| `electrode_faces` 与 `electrode_ids` | `(K,3)` 外表面三角形，`(K,)` 电极标签。每片归属一个电极，标签从 0 连续编号 |
| `channels` | `(M,4)`，每行 `[I+, I−, V+, V−]`。参考和目标是相同顺序的 `(M,)` 有符号实数电压 |
| `current` 与 `contact_impedance` | 正激励电流，正接触阻抗标量或逐电极给定。采用物理量时使用 m、A、V、Ω·m² 和 S/m 的一致单位 |
| `background` | 正背景电导率标量或每个四面体的背景，共 T 个 |

采用实值 P1 电势、分片常数电导率、完整电极模型、互易伴随雅可比与加权 NOSER 单步线性化差分。正则项系数是 `alpha` 乘测量空间矩阵的平均对角值。大幅度非线性变化、复杂接触条件及实际三维采集仍需独立标定和验证。内存主要随 `M × T` 和有效通道数的平方增长。随包论文实测例仅用于二维和伪三维。

### 结果与其他语言

`.save("result.h5")` 保存原始数组和元数据。`.save("result.vtu")` 生成 ParaView 可读的非结构网格，复数分别写入实部和虚部。`.save("result.svg")` 用于实数二维变化图或伪三维分层图。指定文件名再次保存会更新同名文件。

运行 `python examples/api/simulated_2d.py` 后会得到包含 208 通道数据的 JSON 请求，可直接用于跨语言调用。

```bash
python -m pyeidors.api --input results/api-synthetic/lower.json --output results/api-synthetic/lower.h5
```

安装 wheel 后也可使用 `pyeidors-solve`。省略输入、输出路径时从标准输入读取一个 UTF-8 JSON 对象，向标准输出写一个 JSON 结果。输入错误时返回非零退出码，并输出错误信息到标准错误流。以下描述的是 JSON 字段名。

| kind | 其他字段 |
|---|---|
| `2d` | `reference`，`target` 或 `targets`，可选 `weights`、`block` 或 `blocks`，`options` 对应 Solver2D 构造参数 |
| `pseudo3d` | `lower`、`upper` 各含一组二维输入，`options` 配置求解器，`display` 配置插值 |
| `interpolate` | `nodes`、`cells`、`values` 与可选插值参数 `options` |
| `3d` | `model` 包含 Solver3D 的构造参数，另传 `reference`、`target`、可选 `weights` 与 `options.alpha` |

JSON 入口适合实数批处理，每次调用独立。需要复数相量、持续状态或高帧率时，优先使用 Python 对象或[常驻 worker 协议](eithost-1.5.zh-CN.md)。
