# PyEIDORS 1.5.0 · CPU 成像与 EitHost 接入

**Windows x64** · **Python 3.10–3.12** · [English](https://github.com/CBZ199671/PyEIDORS/blob/v1.5.0/RELEASE.md)

## 按需选择一个附件

| 使用场景 | 发布附件 |
| --- | --- |
| 推荐的 Windows 安装包 | `PyEIDORS-1.5.0-Windows-x64-CPU-Setup.exe` |
| Windows CPU 便携版 | `PyEIDORS-1.5.0-Windows-x64-CPU.zip` |
| Windows CPU 与离线 Linux amd64 Docker 镜像 | `PyEIDORS-1.5.0-Windows-x64.zip` |
| 在已有环境中安装 Python 包 | `pyeidors-1.5.0-py3-none-any.whl` |
| 后端源码、wheel、实测示例和离线预览 | `PyEIDORS-1.5.0-EitHost.zip` |
| 供构建和审阅的纯源码 | `PyEIDORS-1.5.0-Source.zip` |

Windows CPU 版自带 Python 3.11.14，启动器需要 Windows 10/11 x64 和 .NET Framework 4.8。离线运行无需另装 Python、Docker、WSL、GPU 环境、采集硬件或 EitHost。可选的 `docker-pyeidors-1.5` 使用相同的 CPU 求解器，需要 Linux 容器模式的 Docker。文件名中带 EitHost 的 ZIP 是后端开发包。上位机请从 [EitHost 发布页](https://github.com/CBZ199671/EitHost/releases) 下载。

## 第一次成像

1. 运行安装程序或完整解压便携包到可写本地目录。打开 **PyEIDORS 1.5**，右上角切到中文，点击 **开始重构 → 查看结果**。保留第 549 轮、上下两层、五层显示和参考校验。
2. 在 **开发示例 → 查看结果** 中尝试 API。双语技术手册在 `docs` 目录。独立 SDK 支持 JSON 请求、流式计算和 HDF5、VTU 导出。
3. 在配套的 EitHost 打开 **帮助 → PyEIDORS 使用指南 → 选择后端目录**。确认 `%LOCALAPPDATA%\Programs\PyEIDORS-1.5` 或选择含 `pyeidors.backend.json` 的自定义目录。等自检完成。移动便携版后需重新选择。

## 复现与兼容性

[公开测量数据](https://doi.org/10.17632/jpmshx9kkh.2)的示例包含两层共 839 帧。第 549 轮的示例会将两个二维重构场和五层伪三维场与数值参考结果比较。中间三层由插值生成。完整三维示例单独使用仿真测量。CPU 求解器采用完整电极模型和固定版本的数值依赖。旧版 FEniCS 工作流需要原有环境。

请分开保留已有版本，升级前备份 `results`。安装程序会为当前用户创建开始菜单入口，可在 Windows 的“已安装的应用”卸载。支持 WSL 工作进程的旧版上位机可使用兼容启动入口。详见 [API 手册](https://github.com/CBZ199671/PyEIDORS/blob/v1.5.0/docs/API.zh-CN.md)及[兼容性说明](https://github.com/CBZ199671/PyEIDORS/blob/v1.5.0/docs/compatibility.zh-CN.md)。

Windows 程序未签名。请从可信来源下载并核对 `SHA256SUMS.txt`。第三方组件及数据集条款见源码许可与第三方说明。
