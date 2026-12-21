# Docker 使用说明

[English](DOCKER.md) · [EitHost 设置](eithost-1.5.zh-CN.md) · [使用指南](start.html?lang=zh)

## PyEIDORS 1.5

Windows CPU 包可直接使用，不需要 Docker。需要统一的 Linux 运行环境、旧版 EitHost 的 WSL 入口，或已有容器部署时可选择 `docker-pyeidors-1.5`。1.5 的轻量镜像提供相同的 CPU 有限元实现和 NumPy、SciPy、h5py。求解代码、网格和实验输入随项目提供。

1. 在 Windows 上启动 Docker Desktop，选择 Linux 容器。若通过 WSL 使用，请启用目标发行版的集成。Linux 可使用 Docker Engine。
2. Windows 含镜像包自带离线归档。源码用户可将单独发布的 `pyeidors-eithost-1.5.0-linux-amd64.tar` 放进解压目录的 `runtime/`。镜像名和原开发环境的固定版本见 `docker/runtime.env`。
3. 新版 EitHost 在“物理运行环境”中选择 `docker-pyeidors-1.5`。旧版通过启动器的“连接 EitHost → 旧版 EitHost 兼容设置”准备。
4. 独立运行时，在包根目录执行下面一条命令。自动模式优先查找本地轻量环境，支持已有的一代开发镜像。缺少镜像和离线文件时首次构建可能需要网络。求解容器禁用网络。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\run.ps1 -Paper
```

```bash
bash examples/eithost/run.sh --paper
```

在 Linux 项目根目录只构建 1.5 环境并导出离线镜像时，可运行以下命令。

```bash
source docker/runtime.env
docker build --platform linux/amd64 -f docker/Dockerfile.eithost -t "$SLIM_IMAGE" .
mkdir -p dist/runtime
docker save --output "dist/runtime/$OFFLINE_ARCHIVE" "$SLIM_IMAGE"
```

## 原一代科研环境

需要 DOLFIN / FEniCS、PyTorch、CUQIpy 或原项目的高级科研工作流时，使用完整的一代 Git 项目和相应开发镜像。1.5 的运行包面向成像和 SDK 使用，精简源码包也不包含完整一代开发工程的所有素材。

在完整仓库中可按[英文原版说明](DOCKER.md)选择预构建镜像、已取得的离线归档或根目录 Dockerfile。本地构建完整环境、CPU 版环境和导入离线镜像的例子如下，请按需选用。

```bash
docker build -t pyeidors-env:local .
docker build -t pyeidors-env:cpu --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .
docker load --input /path/to/pyeidors-env.tar
```

请将大体积镜像归档与源码分开分发。缓存一代开发镜像后可按[同网格 CPU 对照](../examples/benchmark/README.zh-CN.md)复跑数值和时间比较。
