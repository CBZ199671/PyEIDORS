# CPU comparison on the same mesh

[中文](README.zh-CN.md) · [Technical manual](../../docs/manual.html#method)

One local comparison was recorded on 21 December 2026. To repeat it, start in the project root with Docker and a cached classic PyEIDORS Linux/amd64 image.

```bash
bash examples/benchmark/run.sh
```

The container runs without network access. Code, the public mesh and the bundled measured inputs are mounted read-only.

## Conditions

Both implementations ran in one container and Python process, alternating after initialization, loading and JIT warm-up. The environment used DOLFIN 2019.2.0.dev0, NumPy 1.26.4 and SciPy 1.12.0. BLAS and OpenMP were single-threaded. Both calculations used 64-bit floating point.

The ordered disk has 1,398 nodes, 2,650 triangles, P1 potentials, DG0 conductivity, 16 electrodes, 80 contact edges and 208 adjacent voltage channels. Background conductivity was 1 and contact impedance was 0.01. The script builds a FEniCS model of the same mesh and aligns DG0 columns. Both planes use the cycle 549 target from `paper_inputs.h5` with static weighted NOSER and λ = 0.01. This comparison omits temporal filtering.

## Observed times

| Operation | Classic FEniCS | 1.5 CPU | Statistic |
|---|---:|---:|---|
| One forward pass with 16 drives | 6.226 ms | 3.918 ms | Median of 9 |
| Rebuild the background conductivity Jacobian | 966.244 ms | 15.503 ms | Median of 3 |
| Cached weighted NOSER core, per frame | 0.0959 ms | 0.0904 ms | Median of 9 batches of 20 |

The original CPU path uses `EITForwardModel` and `EidorsStyleAdjointJacobian`, solving adjoint fields and projecting gradients. The 1.5 `ForwardModel` reuses 16 fields and vectorizes Jacobian assembly for this protocol. Its time also includes contact sensitivity. The cached comparison supplies each Jacobian to the same NOSER implementation, precomputes the projection and Cholesky factor and times repeated solves. The small difference between cached timings is inconclusive. None of these figures includes startup, communication, acquisition, filtering, interpolation or rendering.

## Maximum absolute differences

| Quantity | Maximum |
|---|---:|
| Unit-background forward voltage | 2.93 × 10⁻¹⁵ |
| Non-homogeneous forward voltage from the lower reconstruction | 1.65 × 10⁻¹⁵ |
| 208 × 2,650 conductivity Jacobian | 1.86 × 10⁻¹⁶ |
| Lower Δσ | 3.29 × 10⁻¹⁵ |
| Upper Δσ | 4.74 × 10⁻¹⁵ |

The field comparison uses the original Jacobian with the common weighted inverse against the 1.5 public `Solver2D.reconstruct` result. The measurements demonstrate consistency for the specified discrete model. They do not establish physical ground-truth accuracy, frame rate or results on different geometries, protocols, GPUs or volumes.
