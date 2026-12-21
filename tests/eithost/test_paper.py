"""The paper profile and legacy 3,806-cell API must remain distinct."""

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

from pyeidors.eithost import Interpolator, Reconstructor
from pyeidors.eithost.mesh import disk

DEMO = Path(__file__).resolve().parents[2] / "examples/eithost"


def sample(i):
    with h5py.File(DEMO / "case/paper_inputs.h5", "r") as f:
        g = f["lower"]
        return dict(
            reference_frame={"real": g["reference"][:]},
            target_frame={"real": g["target"][i]},
            metadata=dict(
                block_number=int(g["block"][i]),
                measurement_weights=g["weights"][i],
                dynamic_kalman_enabled=True,
                dynamic_kalman_mode="fast_image",
                dynamic_kalman_session_id="lower",
                dynamic_kalman_fingerprint="epoch2",
            ),
        )


def test_paper_weighted_noser_and_binding():
    model = Reconstructor(paper=True)
    req = sample(-1)
    result = model.reconstruct(req)
    assert result.metadata["lambda_eff"] == 0.01
    assert result.metadata["contact_impedance"] == 0.01
    assert result.arrays["node_coords"].shape == (1398, 2)
    assert result.arrays["contact_jacobian_208x16"].shape == (208, 16)
    with h5py.File(DEMO / "case/paper_reference.h5", "r") as ref:
        np.testing.assert_allclose(
            result.arrays["raw_conductivity"],
            ref["lower/raw_conductivity"][:],
            rtol=0,
            atol=1e-9,
        )
        assert (
            np.max(abs(result.arrays["conductivity"] - ref["lower/conductivity"][:]))
            > 1e-5
        )
    req["metadata"]["eithost_bound_mesh"] = {**disk().index, "path": "not-used"}
    with pytest.raises(ValueError, match="differs"):
        model.reconstruct(req)
    with pytest.raises(ValueError, match="0.08"):
        disk(0.07, paper=True)


def test_paper_confidence_and_reset():
    model = Reconstructor(paper=True)
    first = model.reconstruct(sample(0)).arrays
    assert first["dynamic_kalman_update_count"] == 1
    second = model.reconstruct(sample(1)).arrays
    assert second["dynamic_kalman_gain_mean"] == pytest.approx(
        0.9495067187260096, abs=1e-11
    )
    assert second["dynamic_kalman_nis_per_dof"] == pytest.approx(
        5.019559794416573e-7, abs=1e-14
    )
    req = sample(1)
    req["metadata"]["dynamic_kalman_reset"] = True
    result = model.reconstruct(req).arrays
    assert result["dynamic_kalman_update_count"] == 1
    np.testing.assert_array_equal(result["conductivity"], result["raw_conductivity"])


def test_paper_kriging_cache_and_uncertainty():
    mesh = disk(paper=True)
    engine = Interpolator(paper=True)
    centers = mesh.nodes[mesh.cells].mean(axis=1)
    fields = centers.T.copy()

    def solve(q):
        return engine.interpolate(
            mesh.nodes, mesh.cells, fields, [-1, 1], [-1, -0.5, 0, 0.5, 1], [q, q]
        )

    result = solve(0.779401305)
    assert result.metadata["neighborhood_size"] == 8
    assert result.metadata["layer_quality_effective"] == [0.78, 0.78]
    assert result.metadata["ell_xy"] == pytest.approx(0.07237156911450857)
    assert not result.metadata["plan_cache_hit"]
    np.testing.assert_array_equal(result.display_layer_values[[0, -1]], fields)
    with h5py.File(DEMO / "case/paper_reference.h5", "r") as ref:
        np.testing.assert_allclose(
            result.relative_variance, ref["variance"][:], atol=1e-8, rtol=0
        )
    other = solve(0.9)
    assert other.metadata["geometry_cache_hit"] and not other.metadata["plan_cache_hit"]
    repeated = solve(0.781)
    assert repeated.metadata["plan_cache_hit"]
    np.testing.assert_array_equal(
        result.display_layer_values, repeated.display_layer_values
    )
    assert np.mean(other.relative_variance) < np.mean(repeated.relative_variance)


def test_short_measurement_only_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEMO))
    import paper
    import reproduce

    def forbidden(*args):
        pytest.fail("opened archived results before computing an independent field")

    # Exercise the final-frame branch with a two-observation fixture.
    monkeypatch.setattr(paper, "FINAL", 117)
    monkeypatch.setattr(paper, "verification_fields", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reproduce",
            "--paper",
            "--no-reference",
            "--block",
            "117",
            "--plane",
            "lower",
            "--output",
            str(tmp_path),
        ],
    )
    reproduce.main()
    report = json.loads((tmp_path / "report.json").read_bytes())
    assert report["planes"]["lower"]["updates"] == 2
    assert report["reference_check"] == "disabled"
    assert (tmp_path / "index.html").is_file()
    assert not (tmp_path / "pseudo3d.result.h5").exists()
