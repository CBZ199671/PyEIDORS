# Third-party notices

PyEIDORS project code is distributed under [MIT](LICENSE). The EitHost-derived quality estimator and reference materials carry [EitHost attribution](src/pyeidors/api/EitHost-LICENSE.txt). The bundled [measurement excerpt](examples/eithost/README.md#sources-and-licenses) comes from [EitHost v2.0.25, Mendeley Data, version 2](https://doi.org/10.17632/jpmshx9kkh.2). Follow the terms on the dataset record and retain its provenance when reusing or redistributing measurements.

Windows releases include a CPython distribution from [python-build-standalone](https://github.com/astral-sh/python-build-standalone) and pinned NumPy, SciPy and h5py wheels. See `runtime/win64/LICENSE.txt` and the individual `.dist-info` licenses under `runtime/win64/packages` in those editions. These terms cover the respective upstream components. The Docker edition also contains the Linux image described in [the Docker guide](docs/DOCKER.md) and the pinned Dockerfile. Its packages retain their own licenses. Windows setup is built with [Inno Setup](https://jrsoftware.org/inno-setup/downloads).

## 中文

PyEIDORS 项目代码采用 [MIT 许可](LICENSE)。基于 EitHost 的质量评估和参考材料保留 [EitHost 署名](src/pyeidors/api/EitHost-LICENSE.txt)。实测摘录来自 [Mendeley Data 上的 EitHost v2.0.25 数据集第 2 版](https://doi.org/10.17632/jpmshx9kkh.2)。请遵守数据页的许可条款，并在复用或分发数据时保留出处。

Windows 版包含 CPython、NumPy、SciPy 和 h5py。各自许可位于 `runtime/win64/LICENSE.txt` 和 `runtime/win64/packages` 内各 `.dist-info` 目录。Docker 版另含[容器说明](docs/DOCKER.zh-CN.md)及 Dockerfile 对应的 Linux 镜像，各组件保留各自许可。Windows 安装程序使用 Inno Setup 构建。
