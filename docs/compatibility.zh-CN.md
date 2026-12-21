# EitHost 与 PyEIDORS 的兼容约定

[English](compatibility.md)

## 按手头的版本选择

| 用户现有环境 | 入口 | 范围 |
|---|---|---|
| 有“PyEIDORS 使用指南”的 EitHost 和 1.5 Windows CPU 包 | 帮助 → PyEIDORS 使用指南 → 选择后端目录 | 选解压后含 `pyeidors.backend.json` 的目录。默认 Windows CPU，用包内解释器。无需先开启动器 |
| 带 Windows 直连的 EitHost 和含镜像的 1.5 包 | 实时成像 → 逆问题 · PyEIDORS → 物理运行环境 → `docker-pyeidors-1.5` | 启动 Docker Desktop 的 Linux 容器，首次加载镜像。该包也能选 Windows CPU |
| 能启动 WSL worker 的旧版 EitHost | PyEIDORS.exe → 连接 EitHost → 旧版 EitHost 兼容设置 | 准备 WSL2 与 Docker，启动器准备后端后选择并启动 EitHost。也可在 WSL 目录选择已有 CPU 环境 |
| 带清单的 WSL / Nix 后端 | 在后端路径选择对应发行版下的安装目录 | 保留旧清单、原路线和命令。运行时及设备由该项目提供，实际支持的协议与网格须一致 |
| 仅有原一代开发镜像 | 使用原有科研环境，或在 1.5 项目内使用兼容脚本 | 镜像本身没有 Windows 直连清单。独立一代研究脚本仍可保留 |
| 新版 Windows worker | 选择解压目录，读取默认路线，执行自检后保存 | 下节定义协议。已用临时适配器连接 1.5 CPU 完成端到端验证，具体后端发布前仍需运行端到端测试 |

版本号与协议号相互独立。分辨是否支持直连，以界面能否选择 Windows CPU 为准。旧版 EitHost.Core 的对接基线为公开提交 `f16d38c`。支持显式 WSL 清单的版本可继续用该方式。没有 worker 接口的更早程序需要先升级前端。切换前结束当前测量。目录必须来自可信发布者，选择时会运行其中的程序。

**恢复旧环境**　保留原目录和数据。选择新目录后，Windows 自检成功才会保存。若已切换，重新选择原目录和原路线。重放有固定路线、网格或精度的归档时，应先恢复匹配版本。禁止把不同单元顺序的图像直接按数组下标拼在一起。

## Windows 后端维护者

本节是供未来实现验证的协议示例。PyEIDORS 1.5 Windows 包继续使用 `pyeidors-1.5-win64`、内置 CPython 与原有路线。不要修改现有包的运行时标识。新实现的入口固定为 `runtime/win64/pyeidors-worker.exe`，不接受清单自定义 Windows 命令、脚本或路径。

```json
{
  "eitHostProtocol": 1,
  "defaultProfile": "example-cpu",
  "requiresCanonicalMeshIndex": true,
  "profiles": {
    "example-cpu": {
      "displayName": "Example CPU",
      "windowsRuntime": "pyeidors-worker-v1",
      "requiresGpu": false,
      "requiresAmgx": false,
      "scalar": "real",
      "precision": "float64"
    }
  }
}
```

- `eitHostProtocol` 是整数主版本。旧清单可以省略。协议 1 可增加可选字段。未知主版本、无效默认路线或缺少必要能力时，停止切换并提示原因。未声明版本不等于具备新运行时能力。
- 新 worker 路线名为 1 至 80 个 ASCII 字符，首字符为字母或数字，后续还可包含点、短横线或下划线。避免使用保留标识 `custom`、`windows-pyeidors-1.5` 和旧包路线名。
- 纯原生 Windows worker 可省略 `workerLaunchCommand`。需要兼容 WSL 的单独清单必须提供有效的 WSL 命令。旧程序仅认识已实现的运行方式。
- `requiresGpu` 要求 worker 自检确认 GPU，`requiresAmgx` 同时要求 `requiresGpu`。后端自行验证驱动、依赖和设备可用性。若设备不可用，应返回非零退出码并在标准错误中解释。用户选择 CPU 后再重试。
- `requiresCanonicalMeshIndex` 为真时，真实求解结果必须包含所需的规范网格索引。精度、拓扑和测量约定仍须与目标工作流相符。复数路线声明 `scalar="complex"` 和 `precision="complex64"` 或 `"complex128"`。

### 固定命令

工作目录为包根目录。EitHost 会将参数逐项传给 worker。示例用同一个 profile 标识。

```text
runtime\win64\pyeidors-worker.exe doctor --profile example-cpu
runtime\win64\pyeidors-worker.exe serve --profile example-cpu
runtime\win64\pyeidors-worker.exe reconstruct --profile example-cpu --input request.json --output result.h5
```

自检成功返回退出码 0，标准输出只写一个 JSON 对象。程序核对路线、零差分、主协议、内存传输和三项成像命令。声明需要 GPU 的路线还必须返回 `"device":"gpu"`。1.5 继续沿用已有自检，对两条 2,650 单元路线额外检查 1,398 个节点。

```json
{
  "status": "ok", "profile": "example-cpu", "zero_control": true,
  "eitHostProtocol": 1, "device": "cpu",
  "transports": ["memory_hdf5_v1"],
  "commands": ["reconstruct", "reconstruct_sequence", "pseudo3d_kriging"]
}
```

### 常驻通信

`serve` 保持标准输入和输出畅通。首行为以换行结尾的 UTF-8 JSON。请求带 `id` 和 `command`。先通过 `capabilities` 返回 `metadata.transports` 和 `metadata.commands`。对内存请求，头中还需提供 `transport`、`payload_format` 和 `payload_bytes`，然后恰好传送指定字节数。二维及序列输入使用 JSON，双层克里金输入使用 HDF5。成功回复与请求同一 `id`、`type="done"`、`status="ok"`，计算结果为 HDF5。**每条完整消息写完立即刷新，只有头部的能力响应也应刷新。中转程序需双向刷新管道。** 诊断日志只写标准错误。收到 `shutdown` 回复后结束。1.5 的消息头上限为 64 KiB，单个载荷上限为 256 MiB。

JSON 命令行 `python -m pyeidors.api` 是一次性开发接口，不能替代上述常驻协议。实现细节以 1.5 的 `src/pyeidors/eithost/wire.py`、`request.py`、`engine.py` 和 EitHost.Core 的读写实现为准。仅有正确的自检回执无法保证成像数据完全兼容。

### 发布前的最小验收

1. 在空配置中选择包，退出并重新加载，确认路径和路线保持。用不支持的主版本再试，原选择应保持。
2. 比较零差分、单帧和有权重的连续序列。更换参考后复位状态，核对单位、符号、节点、连接顺序和单元场。
3. 核对伪三维两端值和插值方差，再保存并回读 HDF5。切换设备后重新执行相同输入。
4. 记录实际后端、精度、冷热启动、端到端延迟和内存。物理三维 API 使用单独体网格，当前 EitHost 的双平面入口用于伪三维。
