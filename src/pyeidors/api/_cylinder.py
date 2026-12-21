"""A small, reproducible two-ring cylinder for volumetric CEM demonstrations."""

from __future__ import annotations

from numbers import Integral
import numpy as np
from ..eithost.request import positive
from ._extrude import extrude


def cylinder(electrodes_per_ring: int, radius: float, height: float):
    """Return nodes, tetrahedra, boundary electrode triangles, IDs and channels."""
    n = electrodes_per_ring
    if not isinstance(n, Integral) or not 4 <= n <= 32:
        raise ValueError("Use 4 to 32 electrodes per ring for the example mesh")
    n = int(n)
    radius = positive(radius, "radius")
    height = positive(height, "height")
    sides = 2 * n
    angle = (np.arange(sides) - 0.5) * 2 * np.pi / sides
    circle = radius * np.column_stack([np.cos(angle), np.sin(angle)])
    xy = np.vstack((np.zeros((1, 2)), circle / 3, 2 * circle / 3, circle))
    cells = []
    for i in range(sides):
        j = (i + 1) % sides
        cells.append([0, i + 1, j + 1])
        for start in (1, 1 + sides):
            a, b = start + i, start + j
            cells.extend(([a, a + sides, b + sides], [a, b + sides, b]))
    xyz, tetra = extrude(xy, np.asarray(cells), np.linspace(-height / 2, height / 2, 7))
    faces, ids = [], []
    stride = len(xy)
    for row, slab in enumerate((1, 4)):
        for k in range(n):
            a = slab * stride + 1 + 2 * sides + 2 * k
            b = a + 1
            faces.extend(([a, b, b + stride], [a, a + stride, b + stride]))
            ids.extend([row * n + k] * 2)
    # Adjacent and axial pairs. Use a disjoint readout pair for each drive.
    pairs = [(row * n + i, row * n + (i + 1) % n) for row in range(2) for i in range(n)]
    pairs.extend((i, i + n) for i in range(n))
    channels = [
        (*drive, *read)
        for drive in pairs
        for read in pairs
        if set(drive).isdisjoint(read)
    ]
    return xyz, tetra, np.asarray(faces), np.asarray(ids), np.asarray(channels)
