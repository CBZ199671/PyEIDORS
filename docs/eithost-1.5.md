# Connect PyEIDORS 1.5 to EitHost

[中文](eithost-1.5.zh-CN.md) · [Manual](manual.html#host) · [Examples](../examples/eithost/README.md) · [Standalone API](API.md) · [Worker protocol](compatibility.md)

EitHost manages acquisition, demodulation, reference selection, channel weights, time-division pairing, regions of interest, archive and replay. PyEIDORS handles difference imaging, optional dynamic estimation and interpolation between two reconstructed planes. Run commands at the root containing `pyeidors.backend.json`.

## Connect on Windows

1. Extract a trusted Windows package and keep its folder intact. In EitHost open **Help → PyEIDORS guide → Select backend folder**. The guide starts in English and has a **中文** button. Alternatively, choose the physical runtime under the PyEIDORS settings in real-time imaging.
2. Select the folder containing `PyEIDORS.exe`, `runtime` and `pyeidors.backend.json`. The default Windows profile is **PyEIDORS 1.5 · Windows CPU**. It includes Python and works without Docker, WSL or a running launcher.
3. For **docker-pyeidors-1.5**, use the image bundle with Docker Desktop in Linux containers mode. The first connection can take longer while the image loads.
4. After a successful self-test EitHost saves the path and profile. Leave this folder in place. Select **Package guide** for the local manual. Stop acquisition before switching. A failed Windows selection keeps the previous configuration.

## Older EitHost with WSL support

Start Docker Desktop and enable integration with the target WSL2 Ubuntu distribution. The adapter needs Python 3.10 or later and uses the standard library. In the 1.5 launcher select **Connect EitHost → Older EitHost versions (WSL2) → Set up backend**. If several distributions are present, specify the right one. Save work and exit any running EitHost after setup succeeds. Choose **Choose and start EitHost** and select `EitHost.App.exe`. This route passes a separate connection configuration to that process.

For manual setup, extract the project on the Linux filesystem, for example `~/apps/PyEIDORS-1.5`. Run the following commands there.

```bash
bash scripts/install-eithost.sh docker
pwd -P
```

Check for status `ok`, `zero_control=true`, 1,398 nodes and 2,650 cells. Use the distribution and the absolute path reported by `pwd -P` in EitHost. The source manifest defaults to the Docker profile. For a local Linux CPU environment use the following command instead.

```bash
bash scripts/install-eithost.sh cpu
```

The CPU setup uses the project environment. The optional classic developer image remains available for FEniCS workflows. Avoid nesting Docker inside an interactive container. See [Docker environments](DOCKER.md).

## Profiles and parameters

| Purpose | CPU | Docker |
|---|---|---|
| Measured, real, 2,650 cells | `cpu-paper` | `docker-pyeidors-1.5` |
| Legacy mesh, magnitude or signed real | `cpu-real` | `docker-real` |
| Single-precision complex RM | `cpu-complex64` | `docker-complex64` |
| Double-precision complex RM | `cpu-complex128` | `docker-complex128` |

Start with separate output folders. Keep original archives intact. If a native HDF5 operation fails on a long or non-ASCII path, try a short writable local path. Do not mix meshes with different canonical ordering.

- **Measured workflow.** Select a 2,650-cell profile, mesh size 0.08, weighted NOSER with λ = 0.01, target minus reference, image Kalman and relative process noise 0.05. For display use five planes over normalized height 2, three neighbors, spatial range 2.5 and axial range 1. The host still controls explicit numerical settings. The cycle 549 baseline starts at cycle 116 for the lower plane and 145 for the upper plane. Both use reference epoch 2. Maintain independent continuous states.
- **Legacy control.** Use `docker-real` or `cpu-real`, size 0.08, NOSER λ = 0.1, target minus reference and no temporal filtering. The measurement excerpt already includes channel weights.
- **Pairing.** EitHost validates the devices, cycles, slots, quality and reference epochs for two time-divided planes. Each has separate reference and weights. The host derives `layer_quality` from image quality, fit and dynamic diagnostics. The measured example uses the public host's fit rule. The legacy example uses relative residuals.
- **Complex routes.** Use the real and imaginary parts from one reference epoch. Magnitude-only archives must remain on a magnitude route. The public measured excerpt is magnitude-only.

## Windows interoperability check for developers

Use a Windows checkout of EitHost.Core and its supported .NET SDK. Replace the example paths with your own. The harness uses a separate temporary data root and bundled measurements.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\examples\eithost\host-smoke\verify.ps1 -EitHostRoot 'D:\src\EitHost' -Distro 'Ubuntu-22.04' -Repository '/home/your-wsl-user/apps/PyEIDORS-1.5' -Profile docker-pyeidors-1.5
```

The harness covers memory and file exchange, dynamic updates, contacts, regularizers, two-plane Kriging and HDF5 replay. On the measured profiles it also compares both histories and their final five-plane field. A temporary native protocol-1 adapter forwarding to this CPU backend also passed the measured run and archive reopening. Hardware and future backend implementations require separate validation.

## Numerical conventions

The adjacent protocol drives −1 at electrode s and +1 at s+1. For k from 2 through 14, row 13s+k−2 measures V(s+k)−V(s+k+1), with indices modulo 16. In the measured mesh the first electrode is centered on +Y and numbering is counterclockwise. Each covers half a sector and five boundary edges. Background is 1, contact impedance 0.01. Only mesh size 0.08 is accepted for this canonical mesh.

The legacy mesh defaults to 3,806 cells, a physical radius of 0.025 m, display radius 1 and contact parameter 10⁻⁶. Both models use P1 potentials, cellwise constant conductivity and the complete electrode boundary model. Reciprocity reuses 16 drive solutions for the 208-row Jacobian and contact derivative. The measured NOSER diagonal uses the square root of the weighted normal matrix diagonal. The legacy baseline uses the unweighted diagonal.

The measured image filter acts on conductivity. Keep states separate by device, session and reference. EitHost has already waited two frames for the centered time alignment. Do not repeat that delay on the supplied data. Use the same ordered mesh and matched times for both planes. Interpolation preserves endpoints, and the variance describes model uncertainty. The three inner planes do not add cross-plane voltage observations.

### Stable and historical interpolation

The measured mesh and fast image Kalman history are independent of the interpolation mode. Stable Kriging uses shortest paths along mesh edges (nodes) or the shared-edge dual graph (cells), a Matérn 3/2 kernel and an affine axial drift. A three-site metric is Euclidean. For wider patches, the operator projects the anchored Gram matrix to the positive semidefinite cone, restores target radii and checks the covariance by Cholesky factorization. The per-plane diagonal term is 10⁻⁶ + 0.1(1 − q)² with the supplied quality q. This prevents the very large, opposing weights that can appear with the original eight-site patch metric.

By default `pseudo3d_kriging` uses stable interpolation on both mesh profiles. For historical comparisons only, set `interpolation_mode` to `"archive"` in the HDF5 `config_json` and use eight sites. This preserves the earlier distance, quality quantization and relative variance calculation. Older backends may reject this optional key. Omit it for live requests. See [the numerical check](../examples/eithost/README.md) and [API](API.md).

## Exchange, recovery and references

For a one-off real-valued request use the [JSON CLI](API.md). Persistent jobs use the [worker protocol](compatibility.md). Each side must flush each complete message. Read diagnostic details on standard error and in the EitHost system log. When a sequence fails, restore a consistent state from its reference.

The [measured case](../examples/eithost/README.md) records numerical errors and provenance. See the [same-mesh comparison](../examples/benchmark/README.md) for timings. The public host baseline is [EitHost.Core f16d38c](https://github.com/CBZ199671/EitHost/tree/f16d38cc53fd127a49859b3e3adf2f064e61509f). Numerical checks cover the specified input and arrays. They do not establish a hardware frame rate or pixel identity between different renderers.
