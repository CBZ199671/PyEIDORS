"""The published v1 disk, electrode labels, and EitHost's canonical index contract."""

from __future__ import annotations

import hashlib
from io import BytesIO
import sys
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import Delaunay

MESH_NAME = "mesh_16e_r0p025_ref10_cov0p5"
DEFAULT_SIZE = 0.08
RADIUS_M = 0.025
SCHEMA = "canonical-mesh-index-v2"
PAPER_NAME = "eithost_2650"
# These are EitHost archive identifiers for one fixed, ordered public mesh.
# Never assign them to a resampled disk or a different triangulation.
PAPER_INDEX = {
    "logical_mesh_fingerprint": "60fd2d34697f16bb093a57d471a82cb9bb03c7643c84377be0a199011f5d48db",
    "ordered_index_fingerprint": "f3888192b4ee8ab83c34ae03f54fa9f36da96718daa6c4e631074df1a9394bb8",
}


def digest(*arrays):
    """Include shape and dtype so that mismatched index spaces cannot alias."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}:{a.shape}:".encode("ascii"))
        h.update(a)
    return h.hexdigest()


@dataclass(frozen=True, eq=False)
class Disk:
    xy: np.ndarray  # coordinates in the selected CEM model
    cells: np.ndarray
    edges: np.ndarray  # electrode facets only
    electrodes: np.ndarray  # 0-based electrode for each facet
    name: str
    radius: float = RADIUS_M
    contact_impedance: float = 1e-6

    @cached_property
    def nodes(self):
        # EitHost uses radius 1 for visualization, ROI and normalized Z.
        return self.xy / self.radius

    @cached_property
    def index(self):
        if self.name == PAPER_NAME:
            return dict(
                mesh_index_schema=SCHEMA,
                parameter_entity="cell",
                coordinate_decimals=12,
                coordinate_quantization_step=1e-12,
                **PAPER_INDEX,
            )
        q = np.rint(self.nodes * 1e12).astype("<i8")
        order = np.lexsort(q.T[::-1])
        remap = np.argsort(order)
        cells = np.sort(remap[self.cells], axis=1).astype("<i4")
        facets = np.column_stack(
            (self.electrodes, np.sort(remap[self.edges], axis=1))
        ).astype("<i4")
        logical = digest(
            q[order],
            cells[np.lexsort(cells.T[::-1])],
            facets[np.lexsort(facets.T[::-1])],
        )
        return {
            "mesh_index_schema": SCHEMA,
            "parameter_entity": "cell",
            "logical_mesh_fingerprint": logical,
            "ordered_index_fingerprint": digest(
                q,
                self.cells.astype("<i4"),
                self.edges.astype("<i4"),
                self.electrodes.astype("<i4"),
            ),
            "coordinate_decimals": 12,
            "coordinate_quantization_step": 1e-12,
        }

    def check_binding(self, binding):
        if binding is None:
            return
        for key in ("logical_mesh_fingerprint", "ordered_index_fingerprint"):
            if binding.get(key) != self.index[key]:
                raise ValueError(
                    f"EitHost DataRoot {key} differs from the selected v1.5 mesh. "
                    "Select the matching mesh size or a separate DataRoot."
                )
        if isinstance(binding["path"], bytes):
            _check_artifact(self, binding["path"], 0, 0)
            return
        p = Path(binding["path"])
        s = p.stat()
        _check_artifact(self, str(p), s.st_size, s.st_mtime_ns)


# Retain the current immutable artifact check only. Use identity for Disk since
# comparing NumPy arrays via generated dataclass equality is ambiguous.
@lru_cache(maxsize=2)
def _check_artifact(disk, path, size, mtime):
    with h5py.File(BytesIO(path) if isinstance(path, bytes) else path, "r") as f:
        for name, expected in (
            ("node_coords", disk.nodes),
            ("cell_connectivity", disk.cells),
        ):
            ds = f[f"mesh/{name}"]
            if ds.shape != expected.shape or not np.array_equal(ds[...], expected):
                raise ValueError(f"Bound mesh {name} or its order changed")
        for key in (
            "mesh_index_schema",
            "parameter_entity",
            "logical_mesh_fingerprint",
            "ordered_index_fingerprint",
        ):
            if f[f"metadata/run/{key}"].asstr()[()] != disk.index[key]:
                raise ValueError(f"Bound mesh {key} disagrees with its request")


def _mesh_file(filename):
    roots = (
        Path(__file__).resolve().parents[3] / "eit_meshes",
        Path(sys.prefix) / "share/pyeidors/eit_meshes",
        Path(__file__).resolve().parents[2] / "share/pyeidors/eit_meshes",
    )
    for root in roots:
        if (root / filename).is_file():
            return root / filename
    raise FileNotFoundError(f"Missing PyEIDORS mesh in eit_meshes: {filename}")


def _published():
    root = _mesh_file(f"{MESH_NAME}_domain.h5").parent
    with h5py.File(root / f"{MESH_NAME}_domain.h5", "r") as f:
        xy = f["data0"][:]
        # The classic DOLFIN reader sorts local vertices within each triangle.
        cells = np.sort(f["data1"][:].astype(np.int32), axis=1)
    with h5py.File(root / f"{MESH_NAME}_boundaries.h5", "r") as f:
        if not np.array_equal(f["data0"][:], xy):
            raise ValueError("Public boundary and domain nodes disagree")
        edges = f["data1"][:].astype(np.int32)
        tags = f["data2"][:].astype(np.int32)
    # The published association table labels electrodes 1..16 as tags 2..17.
    keep = (tags >= 2) & (tags <= 17)
    return Disk(xy, cells, edges[keep], tags[keep] - 2, MESH_NAME)


def _resample(size):
    """Deterministic disk for non-default GUI mesh sizes, same electrode arcs."""
    # Each electrode covers half of its sector and starts at an exact vertex.
    # Use the published 3,806-cell mesh as the resolution anchor. For a
    # triangle of side h the area is sqrt(3)*h**2/4 on the unit disk.
    h = size / DEFAULT_SIZE * np.sqrt(4 * np.pi / (3806 * np.sqrt(3)))
    count = 32 * int(np.ceil(np.pi / (16 * h)))
    theta = np.pi / 2 - np.pi / 32 + np.arange(count) * (2 * np.pi / count)
    boundary = np.column_stack((np.cos(theta), np.sin(theta)))
    extent = int(np.ceil(1.2 / h))
    row, col = np.mgrid[-extent : extent + 1, -extent : extent + 1]
    points = (
        np.column_stack(
            ((col + 0.5 * (row % 2)).ravel(), (np.sqrt(3) / 2 * row).ravel())
        )
        * h
    )
    inside = points[np.linalg.norm(points, axis=1) < 1 - 0.65 * h]
    xy = np.vstack((boundary, inside)) * RADIUS_M
    cells = np.sort(Delaunay(xy).simplices, axis=1)
    cells = cells[np.lexsort(cells.T[::-1])].astype(np.int32)
    i = np.arange(count, dtype=np.int32)
    tags = i // (count // 32)
    keep = tags % 2 == 0
    edges = np.column_stack((i, (i + 1) % count))[keep]
    return Disk(xy, cells, edges, tags[keep] // 2, f"disk-h{size:g}")


def _paper_mesh():
    """Recover the labeled arcs from the archived EitHost disk in its native order."""
    with np.load(_mesh_file(PAPER_NAME + ".npz"), allow_pickle=False) as file:
        xy, cells = file["nodes"], file["cells"]
    if (
        xy.shape != (1398, 2)
        or cells.shape != (2650, 3)
        or not np.isfinite(xy).all()
        or cells.dtype.kind not in "iu"
        or cells.min() != 0
        or cells.max() != len(xy) - 1
    ):
        raise ValueError("Invalid EitHost paper disk")
    pairs = np.stack([cells.ravel(), np.roll(cells, -1, axis=1).ravel()], axis=1)
    edges, multiplicity = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    boundary = edges[multiplicity == 1]
    # Electrode 1 is centred at +Y. Moving CCW, half each sector is conductive.
    x, y = xy[boundary].mean(axis=1).T
    angle = np.arctan2(-x, y) * 8 / np.pi
    sector = np.rint(angle).astype(np.int32)
    on = np.abs(angle - sector) < 0.25
    labels = sector[on] % 16
    if (
        len(boundary) != 144
        or multiplicity.max() != 2
        or not np.all(np.bincount(labels, minlength=16) == 5)
    ):
        raise ValueError("The paper mesh needs five facets per electrode")
    return Disk(xy, cells, boundary[on], labels, PAPER_NAME, 1.0, 0.01)


@lru_cache(maxsize=3)
def disk(size=DEFAULT_SIZE, paper=False):
    if not 0.025 <= size <= 0.5:
        raise ValueError("Normalized CPU mesh size must be between 0.025 and 0.5")
    default = np.isclose(size, DEFAULT_SIZE, rtol=0, atol=1e-12)
    if paper and not default:
        raise ValueError(
            "The paper profile uses the fixed 0.08 mesh. Select a v1 profile for other sizes."
        )
    if paper:
        model = _paper_mesh()
    else:
        model = _published() if default else _resample(size)
    if not np.array_equal(np.unique(model.electrodes), np.arange(16)):
        raise ValueError("Expected 16 tagged electrodes")
    for array in (model.xy, model.cells, model.edges, model.electrodes, model.nodes):
        array.flags.writeable = False
    return model
