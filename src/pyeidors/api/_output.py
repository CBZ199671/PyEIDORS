"""Dependency-light array, VTK XML and SVG output for the public Python API."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from .fields import Image, LayeredImage


def _hdf(image, path):
    with h5py.File(path, "w") as f:
        f.attrs["metadata_json"] = json.dumps(
            image.metadata, allow_nan=False, default=lambda x: x.item()
        )
        f["node_coords"] = image.nodes
        f["cell_connectivity"] = image.cells
        if isinstance(image, Image):
            f.attrs["kind"] = f"eit-{image.dimension}d"
            f["conductivity"] = image.conductivity
            f["conductivity_change"] = image.change
            f["raw_conductivity"] = image.raw_conductivity
            f["measured"] = image.measured
            f["simulated"] = image.simulated
            if image.quality is not None:
                f.attrs["layer_quality"] = image.quality
        else:
            f.attrs["kind"] = "two-plane-display"
            f["display_z"] = image.z
            f["display_layer_values"] = image.values
            f["relative_variance"] = image.relative_variance


def _vtu(image, path):
    if isinstance(image, LayeredImage):
        xyz, cells, field, var = image.as_tetrahedra()
        values = {image.metadata["quantity"]: field, "relative_variance": var}
    else:
        xyz, cells = image.nodes, image.cells
        if image.dimension == 2:
            xyz = np.column_stack((xyz, np.zeros(len(xyz))))
        values = {
            "conductivity": image.conductivity,
            "conductivity_change": image.change,
        }
    with path.open("w", encoding="utf8") as f:

        def array(name, data, kind="Float64", width=1):
            f.write(
                f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{width}" format="ascii">\n'
            )
            np.savetxt(f, data, fmt="%.17g" if kind == "Float64" else "%d")
            f.write("</DataArray>\n")

        f.write(
            '<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
        )
        f.write(
            f'<UnstructuredGrid><Piece NumberOfPoints="{len(xyz)}" NumberOfCells="{len(cells)}">\n<Points>\n'
        )
        array("Points", xyz, width=3)
        f.write("</Points><Cells>\n")
        array("connectivity", cells, "Int32")
        array("offsets", np.arange(1, len(cells) + 1) * cells.shape[1], "Int32")
        array("types", np.full(len(cells), 5 if cells.shape[1] == 3 else 10), "UInt8")
        f.write("</Cells><CellData>\n")
        for name, v in values.items():
            if np.iscomplexobj(v):
                array(name + "_real", v.real)
                array(name + "_imag", v.imag)
            else:
                array(name, v)
        f.write("</CellData></Piece></UnstructuredGrid></VTKFile>\n")


def _svg(image, path):
    if isinstance(image, Image):
        if image.dimension != 2 or np.iscomplexobj(image.change):
            raise ValueError(
                "SVG accepts real 2D or layered fields. Use .vtu or .h5 for 3D or complex fields"
            )
        fields = image.change[None, :]
        captions = ["2D"]
        title = "Conductivity change"
    else:
        fields = image.values
        captions = [f"z = {z:.5g}" for z in image.z]
        title = {"change": "Conductivity change", "conductivity": "Conductivity"}.get(
            image.metadata["quantity"], "Cell field"
        )
    lo, hi = float(fields.min()), float(fields.max())
    mid = 0 if title == "Conductivity change" else (lo + hi) / 2
    span = max(abs(lo - mid), abs(hi - mid))
    colors = np.array([[26, 72, 146], [244, 247, 248], [184, 39, 55]])
    columns = min(5, len(fields))
    width, height = columns * 250, math.ceil(len(fields) / columns) * 252 + 99
    center = (image.nodes.min(axis=0) + image.nodes.max(axis=0)) / 2
    xy = (image.nodes - center) * [1, -1] * 205 / np.ptp(image.nodes, axis=0).max()
    points = [f"{x:.3f},{y:.3f}" for x, y in xy]
    paths = ["M" + " ".join(points[i] for i in cell) + "Z" for cell in image.cells]
    with path.open("w", encoding="utf8") as f:
        f.write(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Times New Roman,serif" text-anchor="middle" fill="#173444">\n'
        )
        f.write(
            '<rect width="100%" height="100%" fill="white"/><defs><linearGradient id="s"><stop stop-color="#1a4892"/><stop offset=".5" stop-color="#f4f7f8"/><stop offset="1" stop-color="#b82737"/></linearGradient></defs>\n'
        )
        f.write(f'<text x="{width / 2}" y="29" font-size="21">{title}</text>\n')
        for k, values in enumerate(fields):
            t = (values - mid) / (span or 1)
            rgb = np.rint(
                colors[1]
                + np.abs(t)[:, None] * (colors[np.where(t < 0, 0, 2)] - colors[1])
            ).astype(int)
            f.write(
                f'<g transform="translate({125 + (k % columns) * 250} {154 + (k // columns) * 252})">\n'
            )
            for p, color in zip(paths, rgb):
                code = "#%02x%02x%02x" % tuple(color)
                f.write(
                    f'<path d="{p}" fill="{code}" stroke="{code}" stroke-width=".35"/>\n'
                )
            f.write(f'<text y="128" font-size="18">{captions[k]}</text></g>\n')
        f.write(
            f'<rect x="{width / 2 - 82}" y="{height - 43}" width="164" height="10" fill="url(#s)"/>\n'
        )
        for x, value in ((-82, mid - span), (0, mid), (82, mid + span)):
            f.write(
                f'<text x="{width / 2 + x}" y="{height - 13}" font-size="14">{value:.4g}</text>'
            )
        f.write("</svg>\n")


def save(image, filename):
    path = Path(filename)
    writer = {".h5": _hdf, ".hdf5": _hdf, ".vtu": _vtu, ".svg": _svg}.get(
        path.suffix.lower()
    )
    if writer is None:
        raise ValueError("Expected a .h5, .vtu or .svg output path")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        writer(image, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
