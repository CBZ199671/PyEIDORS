"""Continuous display fields on the supplied simplices, independent of the solver."""

from __future__ import annotations

from base64 import b64encode
import struct
import zlib

import numpy as np


def project_cells_to_nodes(nodes, cells, values):
    """Area/volume-weighted nodal display values on triangles or tetrahedra.

    The last dimension of values must match the ordered cells. A leading
    dimension can hold planes, frames or fields. This does not change the
    inverse solution. Unused nodes have no estimate and return NaN.
    """
    xy = np.asarray(nodes, dtype=float)
    tri = np.asarray(cells)
    field = np.asarray(values)
    if (
        xy.ndim != 2
        or xy.shape[1] not in (2, 3)
        or tri.ndim != 2
        or not len(tri)
        or tri.shape[1] != xy.shape[1] + 1
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= len(xy)
        or field.ndim not in (1, 2)
        or field.shape[-1] != len(tri)
        or not np.isfinite(xy).all()
        or not np.isfinite(field).all()
    ):
        raise ValueError(
            "Expected finite cell fields on indexed triangles or tetrahedra"
        )
    p = xy[tri]
    # A common factor (2! or 3!) cancels in the weighted average.
    weights = np.abs(np.linalg.det(p[:, 1:] - p[:, :1]))
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Degenerate cell in display mesh")
    ids = tri.astype(np.intp, copy=False).T.ravel()
    total = np.bincount(ids, np.tile(weights, tri.shape[1]), minlength=len(xy))
    total[total == 0] = np.nan
    out = np.zeros(
        (len(xy), len(np.atleast_2d(field))), dtype=np.result_type(field, float)
    )
    data = np.atleast_2d(field).T * weights[:, None]
    for indices in tri.T:
        np.add.at(out, indices, data)
    result = out.T / total
    return result[0] if field.ndim == 1 else result


class TriangleRaster:
    """Cache a barycentric pixel map; never retriangulate or bridge holes."""

    def __init__(self, nodes, cells, size=640):
        self.size = size
        self.cells = np.asarray(cells)
        xy = np.asarray(nodes, dtype=float)
        center = (xy.min(axis=0) + xy.max(axis=0)) / 2
        pixel = (xy - center) * [1, -1] * size / np.ptp(xy, axis=0).max() + size / 2
        indices = np.full((size, size), -1, dtype=np.int32)
        u = np.empty_like(indices, dtype=float)
        v = np.empty_like(u)
        for i, points in enumerate(pixel[self.cells]):
            (x0, y0), (x1, y1), (x2, y2) = points
            ax, ay, bx, by = x1 - x0, y1 - y0, x2 - x0, y2 - y0
            det = ax * by - ay * bx
            left, top = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
            right, bottom = np.minimum(size, np.ceil(points.max(axis=0)).astype(int))
            dx = np.arange(left, right)[None, :] + 0.5 - x0
            dy = np.arange(top, bottom)[:, None] + 0.5 - y0
            b = (dx * by - dy * bx) / det
            c = (ax * dy - ay * dx) / det
            mask = (b >= -1e-10) & (c >= -1e-10) & (b + c <= 1 + 1e-10)
            region = np.s_[top:bottom, left:right]
            indices[region][mask] = i
            u[region][mask] = b[mask]
            v[region][mask] = c[mask]
        self.mask = indices >= 0
        self.tri = self.cells[indices[self.mask]].T
        self.b = u[self.mask]
        self.c = v[self.mask]

    def sample(self, nodal):
        a, b, c = np.asarray(nodal)[self.tri]
        return a + self.b * (b - a) + self.c * (c - a)

    def png(self, nodal, center, span):
        values = self.sample(nodal)
        t = np.clip((values - center) / (span or 1), -1, 1)
        palette = np.array([[26, 72, 146], [244, 247, 248], [184, 39, 55]])
        rgb = np.rint(
            palette[1]
            + np.abs(t)[:, None] * (palette[np.where(t < 0, 0, 2)] - palette[1])
        )
        rgba = np.zeros((self.size, self.size, 4), dtype=np.uint8)
        rgba[self.mask, :3] = rgb
        rgba[self.mask, 3] = 255

        def chunk(kind, data):
            return (
                struct.pack(">I", len(data))
                + kind
                + data
                + struct.pack(">I", zlib.crc32(kind + data))
            )

        header = struct.pack(">IIBBBBB", self.size, self.size, 8, 6, 0, 0, 0)
        # PNG Sub filter on each RGBA row, with transparent pixels outside the mesh.
        rgba[:, 1:] = rgba[:, 1:] - rgba[:, :-1]
        lines = np.ones((self.size, 1 + 4 * self.size), dtype=np.uint8)
        lines[:, 1:] = rgba.reshape(self.size, -1)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(lines.tobytes(), 6))
            + chunk(b"IEND", b"")
        )

    def data_uri(self, nodal, center, span):
        return "data:image/png;base64," + b64encode(
            self.png(nodal, center, span)
        ).decode("ascii")
