"""Build the English and Chinese manuals and plot the measured example fields.

Usage: python packaging/manual.py results/api-measurements
Run examples/api/measurements.py --verify first. The report uses computed arrays.
"""

import argparse
from html import escape
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def triangles(nodes, cells, values, mid, span, caption):
    # One vector path per color. All panels of a quantity share a single scale.
    coords = np.rint(500 + nodes[:, :2] * [491, -491]).astype(int)
    points = [f"{x},{y}" for x, y in coords]
    colors = np.array([[26, 72, 146], [244, 247, 248], [184, 39, 55]])
    groups = {}
    for (a, b, c), v in zip(cells, values, strict=True):
        key = round(float((v - mid) / span) * 48)
        groups.setdefault(key, []).append(f"M{points[a]}L{points[b]}L{points[c]}Z")
    parts = [
        '<svg viewBox="0 0 1000 1000" role="img" aria-label="' + escape(caption) + '">'
    ]
    for key, tris in sorted(groups.items()):
        t = min(abs(key) / 48.0, 1)
        rgb = np.rint(colors[1] + t * (colors[0 if key < 0 else 2] - colors[1]))
        color = "#" + "".join(f"{int(c):02x}" for c in rgb)
        parts.append(
            f'<path fill="{color}" stroke="{color}" stroke-width="1.1" stroke-linejoin="round" d="{"".join(tris)}"/>'
        )
    parts.append(
        '<circle cx="500" cy="500" r="491" fill="none" stroke="#000000" stroke-width="3"/></svg>'
    )
    return (
        "<figure>"
        + "".join(parts)
        + "<figcaption>"
        + escape(caption)
        + "</figcaption></figure>"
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
    images = []
    for i, label in ((0, "lower"), (-1, "upper")):
        with h5py.File(source / (label + ".h5"), "r") as f:
            change = f["conductivity_change"][:]
            np.testing.assert_array_equal(cells, f["cell_connectivity"][:])
            np.testing.assert_allclose(planes[i], f["conductivity"][:])
            images.append(
                triangles(
                    nodes,
                    cells,
                    change,
                    0,
                    0.023,
                    "Lower · 434" if i == 0 else "Upper · 405",
                )
            )
    layers = [
        triangles(nodes, cells, field, 1, 0.023, f"z = {depth:g}")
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
