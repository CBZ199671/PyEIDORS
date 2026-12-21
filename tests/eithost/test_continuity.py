"""Regression coverage for cell fields, before shading or palette selection."""

from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from pyeidors.api import interpolate_pseudo3d, project_cells_to_nodes
from pyeidors.api.projection import TriangleRaster
from pyeidors.eithost.engine import Engine, REQUEST_SCHEMA
from pyeidors.eithost.mesh import disk
from pyeidors.eithost.operators import adjacency


def test_measured_interior_continuity_and_worker_parity():
    # Isolate the interpolator with the published pair of measured endpoints.
    root = Path(__file__).resolve().parents[2] / "examples/eithost/case"
    mesh = disk(paper=True)
    with h5py.File(root / "paper_reference.h5") as f:
        history = f["values"][:]
        z = f["display_z"][:]
    inputs = history[[0, -1]].copy()
    quality = [0.779401305, 0.779401305]
    i, j = adjacency(mesh.nodes, mesh.cells, "cell").nonzero()

    def jumps(field):
        return np.sqrt(np.mean((field[:, i] - field[:, j]) ** 2, axis=1))

    worker = Engine(paper=True)

    def run(settings):
        payload = BytesIO()
        with h5py.File(payload, "w") as f:
            f.attrs.update(
                schema=REQUEST_SCHEMA,
                metadata_json="{}",
                parameter_entity="cell",
                config_json=json.dumps(settings),
            )
            f["node_coords"], f["cell_connectivity"] = mesh.nodes, mesh.cells
            f["layer_values"], f["source_z"] = inputs, z[[0, -1]]
            f["display_z"], f["layer_quality"] = z, quality
        response = worker.execute("pseudo3d_kriging", payload.getvalue())
        with h5py.File(BytesIO(response)) as f:
            return (
                f["display_layer_values"][:],
                f["relative_variance"][:],
                json.loads(f.attrs["metadata_json"]),
            )

    for k in (3, 8):
        kwargs = {} if k == 3 else dict(neighbors=k)
        view = interpolate_pseudo3d(
            mesh.nodes, mesh.cells, inputs, quality=quality, **kwargs
        )
        actual, variance, meta = run({"neighborhood_size": k})
        np.testing.assert_array_equal(view.values, actual)
        np.testing.assert_array_equal(view.relative_variance, variance)
        np.testing.assert_array_equal(actual[[0, -1]], inputs)
        np.testing.assert_array_equal(variance[[0, -1]], 0)
        assert meta["interpolation_mode"] == "stable" and meta["neighborhood_size"] == k
        assert meta["max_abs_weight"] < 1 and meta["guarded_values"] == 0
        assert (
            np.isfinite(variance).all()
            and (variance >= 0).all()
            and (variance <= 1).all()
        )
        assert jumps(actual)[1:-1].max() <= jumps(inputs).max()
        assert jumps(actual)[2] < 0.3 * jumps(history)[2]
    archived, _, meta = run({"interpolation_mode": "archive"})
    np.testing.assert_allclose(archived, history, atol=1e-9, rtol=0)
    assert meta["interpolation_mode"] == "archive"
    # An explicit historical request cannot leak into a subsequent live one.
    current, _, meta = run({})
    assert meta["interpolation_mode"] == "stable" and meta["neighborhood_size"] == 3
    assert jumps(current)[2] < 0.3 * jumps(history)[2]
    with pytest.raises(ValueError, match="interpolation_mode"):
        run({"interpolation_mode": "invalid"})


def test_continuous_projection_winding_holes_and_exact_raw_cells():
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [-2.0, 1.0]])
    cells = np.array([[0, 1, 2], [0, 3, 2]])
    fields = np.array([[0.0, 4.0], [5.0, 5.0]])
    original = fields.copy()
    projected = project_cells_to_nodes(nodes, cells, fields)
    np.testing.assert_allclose(projected, [[3, 0, 3, 4], [5, 5, 5, 5]])
    np.testing.assert_array_equal(fields, original)
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    raster = TriangleRaster(square, cells, size=32)
    assert raster.mask.all()
    # Both triangles, including all 32 pixels on their diagonal, must agree
    # with the exact affine field at the pixel center.
    y, x = np.mgrid[:32, :32]
    v = raster.sample(square[:, 0] + 2 * square[:, 1]).reshape(32, 32)
    np.testing.assert_allclose(v, (x + 0.5) / 32 + 2 * (1 - (y + 0.5) / 32), atol=1e-12)
    half = TriangleRaster(square, cells[:1], size=32)
    assert not half.mask[0, 0] and half.mask[-1, -1]
    with pytest.raises(ValueError, match="Degenerate"):
        project_cells_to_nodes(square, np.array([[0, 1, 1]]), [0])
