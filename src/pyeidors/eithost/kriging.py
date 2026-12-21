"""Two-plane universal Kriging on mesh geodesics, without cross-plane voltages."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from .mesh import digest
from .operators import adjacency
from .request import positive

ALGORITHM = "quality_aware_anisotropic_universal_kriging_2p5d_v2"


@dataclass(frozen=True)
class Volume:
    display_layer_values: np.ndarray
    relative_variance: np.ndarray
    metadata: dict


def _neighborhoods(graph, count, *, local=False):
    """Exact local Dijkstra searches; never allocate a dense all-pairs graph."""
    neighbors = [
        list(zip(graph.indices[a:b].tolist(), graph.data[a:b].tolist()))
        for a, b in zip(graph.indptr[:-1], graph.indptr[1:])
    ]

    def nearest(root, required=None):
        queue = [(0.0, root)]
        found = {}
        while queue:
            d, i = heappop(queue)
            if i in found:
                continue
            found[i] = d
            if required is not None:
                required.discard(i)
                if not required:
                    return found
            elif len(found) == count:
                return found
            for nxt, length in neighbors[i]:
                if nxt not in found:
                    heappush(queue, (d + length, nxt))
        raise ValueError("Mesh component too small for the requested neighborhood")

    n = graph.shape[0]
    # Break equal-distance ties by canonical site index, including self first.
    sites = np.asarray([list(nearest(i)) for i in range(n)], dtype=np.int32)
    if local:
        # Paper convention: only paths inside the selected patch contribute.
        # Sparse pair indexing avoids constructing the global distance matrix.
        rows = np.repeat(sites, count, axis=1).ravel()
        cols = np.tile(sites, (1, count)).ravel()
        d = np.asarray(graph[rows, cols]).reshape(n, count, count)
        d[d == 0] = np.inf
        axis = np.arange(count)
        d[:, axis, axis] = 0
        for pivot in axis:
            via = d[:, :, pivot, None] + d[:, None, pivot, :]
            np.minimum(d, via, out=d)
        if not np.isfinite(d).all():
            raise ValueError("Disconnected neighborhood in paper Kriging")
        return sites, d, float(np.median(graph.data)), 0
    required = [set() for _ in range(n)]
    for group in sites.tolist():
        for i in group:
            required[i].update(group)
    distances = [nearest(i, targets) for i, targets in enumerate(required)]
    pairwise = np.array(
        [[[distances[i][j] for j in group] for i in group] for group in sites.tolist()]
    )
    corrected = 0
    if count > 3:
        pairwise, corrected = _euclidean_neighborhoods(pairwise)
    return sites, pairwise, float(np.median(graph.data)), corrected


def _euclidean_neighborhoods(distance):
    """Keep target-to-neighbor path lengths for older EitHost 8-site requests.

    Graph metrics on 4+ sites need not embed in Euclidean space. A Matérn
    covariance on such a distance matrix can be indefinite. Embed about site 0,
    projecting negative eigenvalues of the anchored Gram matrix to zero, then
    rescale each embedded vector to its original geodesic radius. This leaves
    all target covariances intact, including at intermediate heights. Only
    neighbor-neighbor distances of non-Euclidean neighborhoods change.
    """
    radius = distance[:, 0, 1:]
    squared = radius**2
    gram = 0.5 * (squared[:, :, None] + squared[:, None, :] - distance[:, 1:, 1:] ** 2)
    val, vec = np.linalg.eigh(gram)
    mask = val[:, 0] < -1e-12 * val[:, -1]
    if not mask.any():
        return distance, 0
    coords = vec[mask] * np.sqrt(np.maximum(val[mask], 0))[:, None, :]
    coords *= (radius[mask] / np.linalg.norm(coords, axis=2))[:, :, None]
    lengths = squared[mask]
    d2 = (
        lengths[:, :, None] + lengths[:, None, :] - 2 * (coords @ coords.swapaxes(1, 2))
    )
    i = np.arange(d2.shape[1])
    d2[:, i, i] = 0
    distance[mask, 1:, 1:] = np.sqrt(np.maximum(d2, 0))
    return distance, int(mask.sum())


def _matern(horizontal, vertical):
    r = np.sqrt(3 * (horizontal**2 + vertical**2))
    return (1 + r) * np.exp(-r)


def _weights(distances, t, axial, nugget, *, paper=False):
    """Two indicator columns span the same universal drift space as [1, z].

    Solve [C F; F.T 0] [w; mu] = [c; f] for every interior target height.
    The Lagrange multipliers enter variance with the minus sign for this system.
    """
    n, k, _ = distances.shape
    m = 2 * k
    z = np.repeat([0.0, 1.0], k)
    drift = np.column_stack((1 - z, z))
    if paper:
        drift = np.column_stack((np.ones_like(z), z - 0.5))
    shape = (n, m + 2, len(t))
    weight = np.empty((n, m, len(t)))
    variance = np.empty((n, len(t)))
    # Bound the working set of the augmented systems even on refined meshes.
    batch = max(1, 2_000_000 // ((m + 2) ** 2 + (m + 2) * len(t)))
    for start in range(0, n, batch):
        s = slice(start, min(start + batch, n))
        d = distances[s]
        matrix = np.zeros((len(d), m + 2, m + 2))
        cov = _matern(np.tile(d, (1, 2, 2)), (z[:, None] - z) / axial)
        idx = np.arange(m)
        cov[:, idx, idx] += np.repeat(nugget, k)
        # Validate the covariance after the optional radial embedding.
        if paper:
            cov[:, idx, idx] += 1e-9
        else:
            np.linalg.cholesky(cov)
        matrix[:, :m, :m] = cov
        matrix[:, :m, m:] = drift
        matrix[:, m:, :m] = drift.T
        rhs = np.empty((len(d), *shape[1:]))
        rhs[:, :m] = _matern(
            np.tile(d[:, :, 0], (1, 2))[:, :, None], (z[:, None] - t) / axial
        )
        rhs[:, m:] = np.stack((1 - t, t))
        if paper:
            # Historic graph distances need not yield a positive definite
            # kernel. The archived method solves the constrained system
            # directly and bounds the resulting relative variance below.
            rhs[:, m:] = np.stack([np.ones_like(t), t - 0.5])
        solution = np.linalg.solve(matrix, rhs)
        weight[s] = solution[:, :m]
        variance[s] = 1 - np.einsum("nkt,nkt->nt", rhs, solution)
    if (
        (not paper and (variance < -1e-9).any())
        or not np.isfinite(variance).all()
        or not np.isfinite(weight).all()
    ):
        raise ValueError("Invalid Kriging covariance at prediction points")
    return weight, variance.T if paper else np.clip(variance.T, 0, 1)


class Interpolator:
    """Reusable, mesh-independent Kriging. Only explicit archive mode uses the old kernel."""

    @classmethod
    def from_mode(cls, mode):
        if mode not in ("stable", "archive"):
            raise ValueError("interpolation_mode must be 'stable' or 'archive'")
        return cls(paper=mode == "archive")

    def __init__(self, *, paper=False):
        self.paper = paper
        self.geometry = self.plan = None
        self._plans = OrderedDict()
        self._baseline = None

    def _paper_weights(self, key, d, t, axial, nugget):
        # The geometric component and its two independent noise coefficients
        # do not depend on frame quality. Solve once per mesh and height grid.
        base_key = key[:-1]
        if self._baseline is None or self._baseline[0] != base_key:
            w0, v0 = _weights(d, t, axial, np.full(2, 1e-6), paper=True)
            energy = np.sum(w0.reshape(len(d), 2, d.shape[1], len(t)) ** 2, axis=2)
            self._baseline = base_key, v0, energy
        _, v0, energy = self._baseline
        coeff, _ = _weights(d, t, axial, nugget, paper=True)
        relative = v0 + np.einsum("npt,p->tn", energy, nugget - 1e-6)
        return coeff, np.clip(relative, 0, 1)

    def interpolate(
        self,
        node_coords,
        cell_connectivity,
        layer_values,
        source_z,
        display_z,
        layer_quality,
        parameter_entity="cell",
        *,
        axial_range_factor=1.0,
        spatial_range_factor=2.5,
        neighborhood_size=None,
        metadata=None,
    ):
        xy = np.asarray(node_coords, dtype=float)
        cells = np.asarray(cell_connectivity)
        v = np.asarray(layer_values, dtype=float)
        z, out, quality = (
            np.asarray(a, dtype=float) for a in (source_z, display_z, layer_quality)
        )
        if neighborhood_size is None:
            neighborhood_size = 8 if self.paper else 3
        k = neighborhood_size
        axial = positive(axial_range_factor, "axial_range_factor")
        spatial = positive(spatial_range_factor, "spatial_range_factor")
        if parameter_entity not in ("cell", "node") or (
            metadata is not None and not isinstance(metadata, dict)
        ):
            raise ValueError("Expected a node or cell field and object metadata")
        if xy.ndim != 2 or xy.shape[1] < 2 or not 3 <= len(xy) <= 100_000:
            raise ValueError("Invalid mesh node coordinates")
        xy = xy[:, :2]
        if (
            cells.ndim != 2
            or cells.shape[1] not in (3, 4)
            or not 1 <= len(cells) <= 100_000
            or cells.dtype.kind not in "iu"
            or cells.min() < 0
            or cells.max() >= len(xy)
            or np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0)
        ):
            raise ValueError("Expected valid zero-based triangles or quadrilaterals")
        n = len(xy) if parameter_entity == "node" else len(cells)
        if v.shape != (2, n) or z.shape != (2,) or quality.shape != (2,):
            raise ValueError("Exactly two compatible source planes are required")
        if not all(np.isfinite(a).all() for a in (xy, v, z, out, quality)):
            raise ValueError("Non-finite mesh, source or display values")
        if (
            out.ndim != 1
            or not 2 <= len(out) <= 129
            or z[1] <= z[0]
            or np.any(np.diff(out) <= 0)
            or not np.allclose(out[[0, -1]], z, rtol=0, atol=(z[1] - z[0]) * 1e-12)
            or np.any((quality < 0) | (quality > 1))
        ):
            raise ValueError(
                "Display heights must span both source planes and quality must be in [0,1]"
            )
        if type(k) is not int or not 1 <= k <= 32:
            raise ValueError("Neighborhood size must be an integer from 1 to 32")
        k = min(k, n)
        if n * k * k > 4_000_000 or n * 2 * k * len(out) > 8_000_000:
            raise ValueError("Neighborhood or Kriging plan exceeds the CPU budget")
        cells = cells.astype(np.int32, copy=False)
        key = (digest(xy, cells), parameter_entity, k)
        geometry_hit = self.geometry is not None and self.geometry[0] == key
        if not geometry_hit:
            self._plans.clear()
            self._baseline = None
            if n == 1:
                # A single cell has no dual edge. Only the two drift constraints
                # remain, with the primal median edge length as the mesh scale.
                scale = float(np.median(adjacency(xy, cells, "node").data))
                self.geometry = (
                    key,
                    np.zeros((1, 1), dtype=int),
                    np.zeros((1, 1, 1)),
                    scale,
                    0,
                )
            else:
                self.geometry = (
                    key,
                    *_neighborhoods(
                        adjacency(xy, cells, parameter_entity), k, local=self.paper
                    ),
                )
            self.plan = None
        _, sites, distances, mesh_scale, corrected = self.geometry
        spacing = z[1] - z[0]
        ell_xy = spatial * mesh_scale
        effective = quality
        if self.paper:
            effective = np.clip(np.rint(quality / 0.02) * 0.02, 0.0, 1.0)
        nugget = 1e-6 + (0.2 if self.paper else 0.1) * (1 - effective) ** 2
        plan_key = (tuple(out), tuple(z), axial, spatial, tuple(effective))
        plan_hit = plan_key in self._plans
        mean = np.empty((len(out), n))
        var = np.zeros_like(mean)
        mean[0], mean[-1] = v
        guarded = 0
        max_weight = 0.0
        if len(out) > 2:
            if plan_hit:
                self._plans.move_to_end(plan_key)
                self.plan = self._plans[plan_key]
            else:
                t = (out[1:-1] - z[0]) / spacing
                if self.paper:
                    values = self._paper_weights(
                        plan_key, distances / ell_xy, t, axial, nugget
                    )
                else:
                    values = _weights(distances / ell_xy, t, axial, nugget)
                self.plan = (plan_key, *values)
                size = sum(a.nbytes for a in values)
                # For a fixed geometry the height count can still vary.
                if size <= 32 * 1024**2:
                    self._plans[plan_key] = self.plan
                    while (
                        len(self._plans) > 4
                        or sum(w.nbytes + v.nbytes for _, w, v in self._plans.values())
                        > 32 * 1024**2
                    ):
                        self._plans.popitem(last=False)
            _, weights, interior = self.plan
            max_weight = float(max(weights.max(), -weights.min()))
            local = v[:, sites].transpose(1, 0, 2).reshape(n, 2 * k)
            estimate = np.einsum("nkt,nk->tn", weights, local)
            # Bound overshoot by observed extrema over the same local support.
            mean[1:-1] = np.clip(estimate, local.min(axis=1), local.max(axis=1))
            guarded = int(np.count_nonzero(mean[1:-1] != estimate))
            var[1:-1] = interior
        if not np.isfinite(mean).all():
            raise ValueError("Non-finite Kriging estimate")
        provenance = {
            **(metadata or {}),
            "algorithm": ALGORITHM,
            "algorithm_id": ALGORITHM,
            "parameter_entity": parameter_entity,
            "display_only": True,
            "true_3d_cem_inverse": False,
            "synthetic_cross_plane_voltage": False,
            "kernel": "matern_3_2",
            "drift": ["1", "z"],
            "distance": "induced_patch_shortest_path"
            if self.paper
            else "mesh_shortest_path",
            "paper_convention": self.paper,
            "interpolation_mode": "archive" if self.paper else "stable",
            "max_abs_weight": max_weight,
            "geometry_cache_hit": geometry_hit,
            "plan_cache_hit": plan_hit,
            "layer_quality_effective": effective.tolist(),
            "quality_quantization_step": 0.02 if self.paper else None,
            "solver_jitter": 1e-9 if self.paper else 0.0,
            "extrema_guard_clip_count": guarded,
            "neighbor_geometry": "radial_gram_psd"
            if corrected
            else "exact_mesh_metric",
            "embedded_neighborhoods": corrected,
            "mesh_scale": mesh_scale,
            "ell_xy": ell_xy,
            "ell_z": axial * spacing,
            "spatial_range_factor": spatial,
            "axial_range_factor": axial,
            "neighborhood_size": k,
            "source_z": z.tolist(),
            "display_z": out.tolist(),
            "layer_quality": quality.tolist(),
            "requested_neighborhood_size": neighborhood_size,
            "layer_nugget": nugget.tolist(),
            "source_planes_exact": True,
            "overshoot_guard": "local_extrema",
            "guarded_values": guarded,
            "variance_normalization": "unit_process_sill_geometric_plus_quality_noise_clipped_0_1"
            if self.paper
            else "unit_sill_clipped_0_1_exact_at_sources",
            "compute_backend": "cpu_numpy_vectorized",
            "accelerator_selection_reason": "accelerator_policy_cpu",
        }
        return Volume(mean, var, provenance)


def interpolate(*args, paper=False, **kwargs):
    """Stateless convenience API. Reuse Interpolator for streaming frames."""
    return Interpolator(paper=paper).interpolate(*args, **kwargs)
