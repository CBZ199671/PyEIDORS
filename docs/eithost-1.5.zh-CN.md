# PyEIDORS 1.5 接入 EitHost

[English](eithost-1.5.md)

1.5 增加了供 EitHost 使用的 CPU 物理重构后端。上位机继续负责采集、解调、参考、通道权重、双套分时配对、ROI、归档和回放。后端负责二维差分反演、可选的动态估计以及两层参数场之间的插值。两者使用 EitHost 现有的清单与 worker 协议。支持该协议的旧版可沿用 WSL 方式。Windows 直连需要带有该入口的 EitHost。

仅重算随附案例请看 [复现指南](../examples/eithost/README.zh-CN.md)。兼容版上位机可直接选择 Windows 便携包。仅旧版或 Linux 安装目录需要 WSL2。独立二次开发见 [API 指南](API.zh-CN.md)。示例命令的工作目录是含 `pyeidors.backend.json` 的 1.5 项目根目录。

[技术手册](manual.zh-CN.html) · [兼容矩阵与 worker 协议](compatibility.zh-CN.md) · [一键示例](API.zh-CN.md#一次运行所有示例) · [同网格 FEniCS 对照](../examples/benchmark/README.zh-CN.md)

## 1　准备 EitHost 后端

新版上位机在 **帮助 → PyEIDORS 使用指南** 中提供离线说明与“选择后端目录”按钮。后端安装后还可直接打开随包手册。

### 在 EitHost 中直接选择（推荐）

1. 完整解压任一 Windows 便携包。打开 EitHost 实时成像设置，在「逆问题 · PyEIDORS」的「物理运行环境」选择 **PyEIDORS 1.5 · Windows CPU**。本机运行使用包内的 Python，无需 WSL、Docker、系统 Python 或启动器。若选 **`docker-pyeidors-1.5`**，先启动 Docker Desktop 的 Linux 容器，使用带镜像的包。
2. 选择含 `PyEIDORS.exe`、`runtime` 和 `pyeidors.backend.json` 的解压目录。通过「PyEIDORS 后端路径」直接选择 Windows 目录也可以，默认采用本机 CPU。
3. 自检通过后，EitHost 使用原有配置保存机制记住路径和后端。换路线时无需重新选择目录。不要移除解压目录。启动器里提供复制路径按钮。参数和数据目录的要求见第 2 节。

新版 EitHost 依据便携版清单中的 `windowsRuntime` 识别直连能力。CPU 内部沿用 `cpu-paper` 配置标识。Windows 版 Docker 通过本机 Python 转发内存消息，仅读挂载代码与网格。显式自检可加载离线镜像。计算进程不联网构建或下载镜像。

### 旧版 EitHost 的 WSL2 兼容入口

若下拉框中尚无 Windows CPU 入口，请展开启动器的「旧版 EitHost 兼容设置」。

1. 启动 Docker Desktop，使用 Linux 容器，启用 WSL2 Ubuntu 的集成。Ubuntu 内需要 Python 3.10 或更高版本，仅用标准库。Windows、Docker Desktop、WSL 和 EitHost 均由使用者自行准备。独立重构和 Windows 直连可以跳过本节。
2. 完整解压 Windows x64 包，双击 `PyEIDORS.exe`，在「连接 EitHost」中点击「准备后端」。发行版名称留空会优先选 Ubuntu，有多个时可输入 `wsl.exe -l -v` 中对应的名称。完整版提供离线镜像，CPU 精简版如无可用本地镜像，首次需要联网构建。
3. 等待自检通过后，先退出已打开的 EitHost，再点击「选择并启动 EitHost」，选中 `EitHost.App.exe`。只对本次启动设置 `EITHOST_RECONSTRUCTION_CONFIG`。下次可直接从同一入口启动。上位机中的网格尺寸、滤波与插值参数见第 2 节。

源码包也可双击 `Setup-EitHost.cmd`，再按第 2 节使用生成的独立配置。默认后端目录为 WSL 的 `~/.local/share/PyEIDORS/1.5.0`，连接配置为 Windows 的 `%LOCALAPPDATA%\PyEIDORS\1.5\connection\eithost.reconstruction.json`。重复准备会复用同版本安装并运行自检。若已存在其他同名目录，脚本会停止并保留它，可用 `scripts/setup-eithost.ps1 -Repository` 指定 WSL 用户家目录下新的 Linux 绝对路径。连接配置专供启动器使用，重新准备时会更新该文件。无需修改系统环境变量或覆盖原有 EitHost 配置。

### 在 WSL 中手动准备

1. 在 Windows 启动 Docker Desktop，选择 Linux 容器。建议启用目标 Ubuntu 发行版的 WSL 集成。WSL 内有标准库 Python 3.10 或更高版本即可，不需要在宿主机安装有限元库。
2. 将完整源码或复现包解压到 WSL 的 Linux 文件系统，例如 `~/apps/PyEIDORS-1.5`。在该目录中执行以下命令。脚本优先使用缓存。离线安装可将 `pyeidors-eithost-1.5.0-linux-amd64.tar` 置于项目根目录的 `runtime/` 下。
3. 看到 `"status": "ok"`、`"zero_control": true`、1,398 个节点和 2,650 个单元后，用 `pwd -P` 输出的绝对目录配置上位机。

```bash
bash scripts/install-eithost.sh docker
pwd -P
```

**镜像选择**　自动模式依次使用本地 `pyeidors/eithost:1.5.0-cpu`、包内离线镜像、已缓存的原一代镜像。如果都没有，使用 [Dockerfile.eithost](../docker/Dockerfile.eithost) 在线构建轻量环境。镜像仅含运行环境，计算代码与网格从项目只读加载。用 `PYEIDORS_RUNTIME=slim` 指定轻量环境，`PYEIDORS_RUNTIME=classic` 指定原一代环境，准备和运行阶段应保持相同设置。只有明确指定 `classic` 且缺少一代镜像时，准备脚本才会下载一代大镜像。固定版本见 [runtime.env](../docker/runtime.env)。

worker 自己使用 `--pull=never`，启动成像时不会临时下载。启动命令为 `docker run --rm --init -i`，标准输入必须保持为二进制管道，不能添加 `-t`。容器断网，根文件系统和挂入的 `src/`、`eit_meshes/` 只读。

每个上位机 worker 保持一个独立进程和容器。伪三维 worker 按需启动，无需重复做两次反演。WSL 侧的标准库适配器读取指定交换文件，或直接转发内存消息。已绑定网格时，仅将指定的小型网格 HDF5 随请求传入，批量内共享。Windows 文件输出由适配器在目标目录原子替换。上位机的数据盘、数据库及整套实验库均无需映射进 worker。WSL 中 Docker 套接字未就绪但可执行 `docker.exe` 时，适配器可通过 Windows CLI 转换只读挂载路径。也可显式设置当前进程的 `PYEIDORS_DOCKER_CLI`。

在已经进入原一代交互容器的情况下，可直接从挂载的项目根目录运行 `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 /opt/final_venv/bin/python -m pyeidors.eithost doctor --profile docker-pyeidors-1.5`。上位机应从 WSL 运行清单命令，避免嵌套启动 Docker。

### 可选的轻量 CPU 环境

```bash
bash scripts/install-eithost.sh cpu
```

此命令在项目的 `.venv` 中使用 `requirements-eithost.txt` 的三个固定依赖。优先用 uv，未安装 uv 时采用 Python 自带的 venv 和 pip。推荐 Python 3.11。此环境单独运行 1.5 后端，完整的一代 FEniCS、PyTorch、CUQI 工作流仍使用原 Docker 环境。

## 2　上位机设置

Windows 直连按上一节选择后端即可。使用 WSL 时，在 EitHost 的实时成像设置中选择后端发行版、1.5 的项目根目录和路线。也可以从 [示例配置](../examples/eithost/eithost.reconstruction.example.json) 创建一个独立 JSON，将 `BackendRepositoryPath` 改为上一步的绝对路径，`DistroName` 改为实际的 WSL 发行版名称。启动前在当前 PowerShell 中设置 `$env:EITHOST_RECONSTRUCTION_CONFIG` 为该文件的绝对路径。无需覆盖原先保存的配置。旧的二代路线名不会自动映射，请明确选择下表之一。

| 输入 | Docker | 本机 CPU |
|---|---|---|
| 论文模式，2,650 单元，实值 | `docker-pyeidors-1.5`（默认） | `cpu-paper` |
| 一代网格，幅值或有符号实部 | `docker-real` | `cpu-real` |
| 复导纳率，单精度 RM | `docker-complex64` | `cpu-complex64` |
| 复导纳率，双精度 RM | `docker-complex128` | `cpu-complex128` |

**先用独立的空 Data 目录进行新计算。** 推荐使用英文路径，例如 `D:\EIT15\Data`。EitHost 的原生 HDF5 归档步骤在部分中文路径下可能失败。上位机在第一次成功重构时把网格、参数实体及顺序绑定到该目录。后续重构必须保持相同网格。1.5 会检查两项指纹、坐标和连接数组，对不匹配的目录明确报错。旧二代实验请保留原目录及其绑定供回放。若需重算旧实验的电压，使用复现指南的只读归档入口，输出写到独立目录。删除绑定文件、替换归档网格或将二代旧结果混入新目录会使实验失去可追溯性。

- **论文模式**　选择 `docker-pyeidors-1.5` 或 `cpu-paper`，尺寸 0.08，NOSER，自定义 λ = 0.01，目标减参考，图像域 Kalman，过程噪声 0.05。伪三维使用 5 层、归一化高度 2、3 邻点，横向与轴向系数分别为 2.5 和 1。选择后端只切换数值实现，上位机发出的明确参数仍然有效。第 549 轮需要下层从 116、上层从 145 开始，参考代次均为 2。两层分别初始化后保持会话连续。
- **一代静态对照**　用 `docker-real`，网格尺寸 0.08，NOSER，自定义 λ = 0.1，目标减参考，关闭动态滤波。已有测量输入自带权重。实时 GUI 的默认 λ 和质量策略可能不同。
- **伪三维**　实时模式由 EitHost 启动两套设备的同轮分时采集。两层共用同一个网格索引，使用各自的参考和权重。上位机负责设备身份、同轮、时隙、质量及参考代次检查。每层的图像质量、拟合误差和动态诊断由上位机换算为两个 `layer_quality` 值。论文示例按公开上位机的拟合质量规则计算，旧版静态对照用相对残差。
- **复数模式**　输入同一参考代次的实部和虚部。缺少相量的历史实验应按原来的幅值模式处理。本接口保留复导纳率、原始动态输入图和预测电压的两个分量。伪三维按上位机提供的实参数场插值。
- **独立神经网络**　WCCN、ResUNet、模型训练和适配由 EitHost 的 `wccn_eit.eithost_worker` 进程负责。此包实现 PyEIDORS 物理接口，不分发神经网络权重、二代求解器、Nix、CUDA 或 AMGX 环境。伪三维接口接受上位机提供的节点场或单元场。

## 3　复核 Windows 对接

有 .NET 10 SDK 与 EitHost 开源源码时，可在 Windows 单独调用 [验证程序](../examples/eithost/host-smoke/verify.ps1)。示例中的项目路径和用户名按实际安装修改。该程序直接引用 `EitHost.Core.csproj`，不启动硬件，临时构建和 HDF5 写入使用新建的临时目录。用英文的 TEMP 路径运行，尤其要避免 Windows 原生 HDF5 归档路径包含非 ASCII 字符。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\host-smoke\verify.ps1 -EitHostRoot 'D:\src\EitHost' -Distro 'Ubuntu-22.04' -Repository '/home/your-wsl-user/apps/PyEIDORS-1.5' -Profile docker-pyeidors-1.5
```

论文路线还会通过公开的 .NET 客户端按每批最多 32 帧发送完整 839 次更新，以 EitHost 自带的质量估计器生成插值请求，最后比对两层原始场、滤波场、五层结果及方差。

它从真实清单启动 worker，核对内存和文件两条路径、固定网格、离线序列、动态状态、三种正则化、接触雅可比、独立插值 worker、体数据组装、上位机原生归档回读与单次进程。选择复值路线时，用已知的非零测试虚部检查跨端传输，实部仍与两层一代基准比较。重复同一输入耗时仅用于观察软件路径，不代表双套硬件帧率。最终打印 `PASS` 表示该次检查通过。

如需检查改动的 Python 模块，在可选的本机 CPU 环境中运行以下命令。

```bash
uv pip install --python .venv/bin/python pytest==8.4.2 ruff==0.14.10
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -o addopts= -q tests/eithost
.venv/bin/ruff check src/pyeidors/eithost examples/eithost tests/eithost
```

## 4　计算约定

### 二维反演和时序

- 使用一代 `StimMeasPatternManager` 的 16 组相邻激励和每组 13 组测量。零基激励 s 在 s 端注入 −1，在 s+1 端注入 +1。第 13s+k−2 行测量 V(s+k)−V(s+k+1)，k 为 2 到 14，电极下标模 16。
- 论文模式从归档读取有序节点和三角形。单位圆盘上第一个电极中心在 +Y，按逆时针编号。每个电极占扇区一半，包括 5 条边，接触阻抗 0.01，背景为 1。仅接受尺寸 0.08。网格文件中不含重构矩阵或测量值。归档索引标识只用于这份固定网格，已有绑定时还核对坐标和连接数组。
- 一代对照使用公开带电极标记的 3,806 单元网格。物理模型半径 0.025 m，显示半径 1，接触阻抗 10⁻⁶。此模式可使用 0.025–0.5 的其他尺寸，非默认尺寸按确定性规则生成三角网格。
- 在两个网格上都使用 P1 电势、DG0 单元电导率、完整电极边界项和零和电极电势约束。利用互易性从 16 次激励解得到 208 行伴随雅可比和 208×16 接触阻抗导数。幅值模式 J = diag(sign(F₀)) J_signed。复数和有符号实部保留符号。
- d 为有方向的原始电压差，W 为 208 通道权重对角阵。反演满足 (JᵀWJ + λR) Δσ = JᵀWd。通过测量空间的 208 维系统求解。论文模式的 NOSER 对角项为 diag(JᵀWJ) 的平方根，一代对照为 diag(JᵀJ) 的平方根。开方前设置相对最大值 10⁻⁶ 的下限。论文模式默认 NOSER λ = 0.01，一代预设为 0.1。Laplace、curvature 为另两条可选的图正则路线。
- `fast_image` 论文模式直接对 1 + Δσ 做逐单元 Kalman 更新。尺度取当前观测和预测电导率的较大绝对值，下限为观测绝对值中位数的 5% 且不低于 10⁻⁶。初始、过程、测量相对标准差分别为 0.5、0.05、0.1，观测方差除以裁剪到 [0.02,1] 的平均通道权重。过程方差按间隔轮数累计。归档案例的转移系数为 1。
- 状态按设备、会话和参考指纹隔离，支持参考复位、图像域或测量域更新、候选异常帧拒绝或方差膨胀。上位机已等待两个居中采样块，后端不额外前瞻。最多保留 32 个会话。批次失败不会推进前半批状态。
- `conductivity` 是最终电导率，`conductivity_change` 为相对于单位背景的变化。启用动态更新时，`raw_conductivity` 保存静态结果。`measured`、`simulated` 分别是测量差和线性预测差。

### 双层插值

伪三维算子放在 PyEIDORS。EitHost 负责选择有效配对、计算质量、展示与保存，独立 Python 程序可复用相同算子。每个常驻 worker 保存最近一次网格几何和至多 4 组插值权重，权重缓存上限 32 MiB。几何或参数变化时重新计算对应部分。二维 NOSER 同样复用最近 4 组逐通道权重对应的投影和分解。

实测网格、时序滤波和插值方式分别设置。默认稳定模式取三个邻域点，使用网格最短路径。三个位置间的距离能嵌入欧氏空间。更大的邻域将锚定 Gram 矩阵投影到半正定锥，恢复各点到目标点的距离并用 Cholesky 分解检查协方差矩阵。质量 q 直接参与对角增量 10⁻⁶ + 0.1(1−q)²，避免旧八邻域核不定时产生相互抵消的极大权重。

历史对照时，将 HDF5 请求的 `config_json` 中的 `interpolation_mode` 设为 `"archive"` 并使用八邻域。实时请求省略该字段，保留旧后端兼容性。历史算法在两个平面选取同一组 8 个位置，包含目标本身。节点场用网格边，单元场按共边中心连线建立邻接图。按最短路径选择邻域，再在邻域内部求点对距离。Matérn-3/2 核为 (1+√3r) exp(−√3r)，其中 r² = (d_mesh/ℓ_xy)² + (Δz/ℓ_z)²。横向尺度为邻接边长中位数的 2.5 倍，轴向尺度为两层间距。两列漂移基张成 [1,z]。

两层质量以 0.02 为步长量化。每层对角增量为 10⁻⁶ + 0.2(1−q)²，求解时另加 10⁻⁹。历史图距离可能产生不定核矩阵，历史算法直接解带漂移约束的线性系统，将预测限制在邻域极值内。相对方差在基准噪声下计算几何项，再叠加基准权重平方对超额噪声的贡献，限制到 [0,1]。

端面严格保留两幅二维反演场，端面插值方差为零。相对方差是模型内指标，不能解释为已标定的位置误差。每对相邻三角面形成的棱柱剖成 3 个四面体用于显示。没有引入跨层电压观测，不能据此宣称完成三维 CEM 反演。

## 5　接口与排错

常驻进程和中转适配器需要在每条完整消息写完后立即刷新管道。包括没有二进制载荷的能力响应。

| 命令 | 输入 | 输出 |
|---|---|---|
| `capabilities` | JSON 行 | `commands` 和 `transports` |
| `reconstruct` | 含 `reference_frame`、`target_frame`、`metadata` 的 JSON | 二维 HDF5，含 `canonical-mesh-index-v2` |
| `reconstruct_sequence` | `{"requests":[...]}`，1–64 帧 | `eit_app_reconstruction_sequence_result_h5_v1`，逐帧位于 `/frames/000000` 等 |
| `pseudo3d_kriging` | `pyeidors_pseudo3d_kriging_request_h5_v1` | `display_layer_values`、`relative_variance`、`metadata_json` |
| `shutdown` | JSON 行 | 正常结束 |

内存协议 `memory_hdf5_v1` 使用 UTF-8 JSON 行头和精确长度的二进制负载。头部不超过 64 KiB，负载不超过 256 MiB。HDF5 输出关闭压缩和 shuffle。文件请求使用 `input` 与 `output`。单次执行方式如下。

```bash
# 论文时序需要持续运行的 worker。独立的伪三维请求可以直接重放。
bash scripts/eithost-docker.sh --mesh eithost pseudo3d_kriging --input results/paper-1.5/pseudo3d.request.h5 --output results/paper-1.5/repeated.h5

# 以下是未带 --paper 的一代静态对照命令。
bash scripts/eithost-docker.sh reconstruct --input results/eithost-1.5/lower.request.json --output results/eithost-1.5/lower-repeat.h5
bash scripts/eithost-docker.sh pseudo3d_kriging --input results/eithost-1.5/pseudo3d.request.h5 --output results/eithost-1.5/volume-repeat.h5
```

低层 Python 接口用 `Reconstructor(paper=True)` 选择实测网格和滤波，`Interpolator()` 使用稳定插值。仅在复算历史五层时用 `Interpolator(paper=True)`。按流复用实例。单层和伪三维 HDF5 可以作为调用格式参考。

- 找不到清单时，核对选中的目录是否直接包含 `pyeidors.backend.json`。WSL 配置请使用 Linux 绝对路径。
- Docker 进程退出时，先在同一发行版执行 `bash scripts/install-eithost.sh docker`。确认 Docker 引擎已启动、固定镜像可用、目录允许只读挂载。
- 数据目录绑定不一致时，保留原归档并为新实验选择另一个目录。单帧 JSON 不能携带与其网格不匹配的 `eithost_bound_mesh`。
- 重构报错时，查看返回的 `error_type`、`error` 和 `traceback`。完整序列请从同一参考重新启动，避免在一次性进程之间期望共享滤波状态。

## 6　随包案例的核验记录

本次开发基于[公开 PyEIDORS 一代源码](https://github.com/CBZ199671/PyEIDORS/tree/a62f8da04f18894ca3bef86f887bc80991b026c1)。表中记录的是这次交付时实际运行的范围，便于复核时选择对照。

| 复核项 | 本次观察 |
|---|---|
| Windows x64 便携版及轻量 Docker | Python 3.11.14、NumPy 1.26.4、SciPy 1.12.0、h5py 3.11.0。独立 CPU、Windows 直连 CPU、Windows 直连 Docker 都完成了同一组 839 帧核验。两条直连路线均已验证 HDF5 回读。原有 WSL2 入口仍支持已公开的 EitHost.Core |
| 原一代 Docker 镜像 | Linux/amd64，Python 3.10.12、NumPy 1.26.4、SciPy 1.12.0、h5py 3.11.0 |
| 论文模式的独立重算 | 公开 EitHost.Core 经 Docker 及另一版客户端经 WSL CPU 均通过 434 + 405 次连续更新。第 549 轮两层滤波场最大绝对误差小于 3×10⁻¹⁵。五层数值最大误差约 1.02×10⁻¹³，方差约 5.38×10⁻¹² |
| 架构耗时示例 | 公开版 .NET 客户端使用轻量镜像，Windows → WSL2 → Docker，常驻进程预热后固定一对输入重复 10 次，两次静态反演加一次插值的中位耗时为 26.04 ms。其中伪三维调用包含数据传输、计算和回读，中位耗时 6.81 ms。串行测量，无采集和磁盘归档。新网格和新权重会增加耗时 |
| 一代对照，第 549 轮两份实测输入 | 一代 FEniCS 参考场与 1.5 两次独立反演的最大单元绝对差分别为 8.67×10⁻¹⁴ 和 6.10×10⁻¹⁴。跨平台核对使用复现脚本的浮点容差 |
| 一代对照，两端实测面与 3 个中间面 | 两端值严格保持，5 层平均相对方差约为 0、0.104851、0.174279、0.104730、0。XDMF 与 HDF5 数组维度一致，45,672 个四面体均为正体积 |
| [公开 EitHost.Core 源码](https://github.com/CBZ199671/EitHost/tree/f16d38cc53fd127a49859b3e3adf2f064e61509f) | Windows .NET 10 经 WSL2 启动一代容器，实值、complex64 和 complex128 均通过上位机协议检查。实值和 complex128 还核对了原生归档回读。采用 8 邻点 |
| 3 邻点兼容 | Windows 本地上位机源码分别经 Docker 实值和 WSL CPU 实值路线完成重构与归档回读 |

复数测试用人为构造的已知虚部检验数据传递。实测摘录仅有幅值。未连接采集硬件，未测量实际采集帧率，未做全归档或二代逐帧对照。数值核验针对指定轮次的归档数据。成图样式与不同渲染器的像素输出可能存在差异。
