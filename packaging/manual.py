"""Build the English and Chinese manuals and plot the measured example fields.

Usage: python packaging/manual.py results/api-measurements
Run examples/api/measurements.py --verify first. The report uses computed arrays.
"""

import argparse
from html import escape
from pathlib import Path

import h5py
import numpy as np

from pyeidors.api.projection import TriangleRaster, project_cells_to_nodes


ROOT = Path(__file__).resolve().parents[1]


def panel(raster, nodal, mid, caption):
    uri = raster.data_uri(nodal, mid, 0.023)
    return (
        f'<figure><svg viewBox="0 0 1000 1000" role="img" aria-label="{escape(caption)}">'
        f'<image x="9" y="9" width="982" height="982" href="{uri}"/>'
        '<circle cx="500" cy="500" r="491" fill="none" stroke="#000000" stroke-width="3"/></svg>'
        f"<figcaption>{escape(caption)}</figcaption></figure>"
    )


def build(source):
    with h5py.File(source / "layers.h5", "r") as f:
        nodes, cells = f["node_coords"][:], f["cell_connectivity"][:]
        planes = f["display_layer_values"][:]
        z = f["display_z"][:]
        variance = f["relative_variance"][:].mean(axis=1)
    if planes.shape != (5, 2650) or len(nodes) != 1398:
        raise ValueError("Expected the measured 2650-cell case and five planes")
    np.testing.assert_allclose(z, np.linspace(-1, 1, 5))
    raster = TriangleRaster(nodes, cells, size=848)
    images = []
    for i, label in ((0, "lower"), (-1, "upper")):
        with h5py.File(source / (label + ".h5"), "r") as f:
            change = f["conductivity_change"][:]
            np.testing.assert_array_equal(cells, f["cell_connectivity"][:])
            np.testing.assert_allclose(planes[i], f["conductivity"][:])
            images.append(
                panel(
                    raster,
                    project_cells_to_nodes(nodes, cells, change),
                    0,
                    "Lower · 434" if i == 0 else "Upper · 405",
                )
            )
    layers = [
        panel(raster, project_cells_to_nodes(nodes, cells, field), 1, f"z = {depth:g}")
        for depth, field in zip(z, planes, strict=True)
    ]
    assets = Path(__file__).parent
    for name in ("manual.html", "manual.zh-CN.html"):
        page = (assets / (name + ".in")).read_text(encoding="utf-8")
        for key, value in {
            "{{STYLE}}": (assets / "manual.css").read_text(encoding="utf-8"),
            "{{IMAGES}}": "".join(images),
            "{{LAYERS}}": "".join(layers),
            "{{VARIANCE}}": "".join(f"<td>{v:.5f}</td>" for v in variance),
        }.items():
            if page.count(key) != 1:
                raise ValueError("Expected one placeholder " + key)
            page = page.replace(key, value)
        path = ROOT / "docs" / name
        path.write_text(page, encoding="utf-8")
        print(path.name, len(page), "characters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    build(parser.parse_args().measurements)
