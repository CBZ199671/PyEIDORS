"""Public result types. Arrays use zero-based cell connectivity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._extrude import extrude


@dataclass(frozen=True, eq=False)
class Image:
    """One reconstruction on triangles (2D) or tetrahedra (3D).

    `measured` and `simulated` are voltage differences in channel order.
    `raw_conductivity` contains the unfiltered result. Quality is available
    for the real 2D model only. Keep complex values until explicitly projected.
    """

    nodes: np.ndarray
    cells: np.ndarray
    conductivity: np.ndarray
    change: np.ndarray
    raw_conductivity: np.ndarray
    measured: np.ndarray
    simulated: np.ndarray
    quality: float | None
    metadata: dict

    @property
    def dimension(self) -> int:
        return self.nodes.shape[1]

    @property
    def centers(self) -> np.ndarray:
        return self.nodes[self.cells].mean(axis=1)

    def save(self, filename: str | Path) -> Path:
        """Export .h5, .vtu or a 2D real change field as .svg."""
        from ._output import save

        return save(self, filename)


@dataclass(frozen=True, eq=False)
class LayeredImage:
    """Two-plane display interpolation on a common triangular mesh.

    Rows of `values` and `relative_variance` correspond to `z`. The first
    and last rows are exact source values, not newly measured axial data.
    """

    nodes: np.ndarray
    cells: np.ndarray
    z: np.ndarray
    values: np.ndarray
    relative_variance: np.ndarray
    metadata: dict

    def as_tetrahedra(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return XYZ, tetrahedra, slab midpoint field and relative variance."""
        xyz, tet = extrude(self.nodes, self.cells, self.z)

        def midpoint(a):
            return np.repeat((a[:-1] + a[1:]) * 0.5, 3)

        return xyz, tet, midpoint(self.values), midpoint(self.relative_variance)

    def save(self, filename: str | Path) -> Path:
        """Write exact display planes (.h5), a volume (.vtu) or slice panel (.svg)."""
        from ._output import save

        return save(self, filename)
