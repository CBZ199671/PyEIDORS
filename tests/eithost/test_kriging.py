import numpy as np
import pytest

from pyeidors.eithost.kriging import Interpolator, interpolate
from pyeidors.eithost.mesh import disk


def test_exact_affine_drift_and_irregular_z():
    xy = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    z = np.asarray([-2, -1.7, 0.25, 1.0, 4.0])
    field = interpolate(
        xy,
        [[0, 1, 2, 3]],
        np.array([[-1] * 4, [11] * 4]),
        z[[0, -1]],
        z,
        [0.01, 0.9],
        "node",
    )
    np.testing.assert_allclose(
        field.display_layer_values, np.tile(2 * z[:, None] + 3, (1, 4)), atol=1e-11
    )
    np.testing.assert_array_equal(field.relative_variance[[0, -1]], 0)
    assert np.all(
        (field.relative_variance[1:-1] > 0) & (field.relative_variance[1:-1] <= 1)
    )


@pytest.mark.parametrize("k", [3, 8])
def test_eithost_defaults_quality_and_cache(k):
    m = disk(0.08)
    xy = m.nodes[m.cells].mean(axis=1)
    layers = np.stack(
        (np.exp(-20 * ((xy - [0.5, -0.2]) ** 2).sum(1)), np.cos(xy[:, 1] * 5))
    )
    z = np.linspace(-1, 1, 5)
    engine = Interpolator()

    def run(q, data=layers):
        return engine.interpolate(
            m.nodes, m.cells, data, [-1, 1], z, q, neighborhood_size=k
        )

    high = run([1.0, 1.0])
    plan = engine.plan
    changed = run([1.0, 1.0], layers * 2)
    assert engine.plan is plan
    np.testing.assert_array_equal(
        changed.display_layer_values, 2 * high.display_layer_values
    )
    low = run([0.05, 1.0])
    assert engine.plan is not plan
    np.testing.assert_array_equal(low.display_layer_values[[0, -1]], layers)
    assert low.relative_variance[1].mean() > high.relative_variance[1].mean()
    assert np.max(abs(high.display_layer_values[2] - layers.mean(axis=0))) > 1e-5
    assert (
        np.max(abs(low.display_layer_values[1] - high.display_layer_values[1])) > 1e-5
    )
    assert (
        low.display_layer_values.min() >= layers.min()
        and low.display_layer_values.max() <= layers.max()
    )
    assert (low.metadata["embedded_neighborhoods"] > 0) == (k == 8)
    assert not low.metadata["synthetic_cross_plane_voltage"]


def test_invalid_source_or_coordinates_rejected():
    xy = [[0, 0], [1, 0], [0, 1]]
    for cells, z, quality in (
        ([[0, 1, 3]], [0, 1], [1, 1]),
        ([[0, 1, 2]], [0, 0], [1, 1]),
        ([[0, 1, 2]], [0, 1], [1, np.nan]),
    ):
        with pytest.raises(ValueError):
            interpolate(xy, cells, np.ones((2, 3)), z, [0, 0.5, 1], quality, "node")
