"""Numerical checks against the public v1 FEM and independent differences."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from pyeidors.eithost.cem import Z_CONTACT, model
from pyeidors.eithost.inverse import Reconstructor
from pyeidors.eithost.mesh import disk

CASE = Path(__file__).resolve().parents[2] / "examples/eithost/case"


def request(plane="lower", **metadata):
    with h5py.File(CASE / f"{plane}.h5", "r") as f:
        group = f["blocks/00000549/input"]
        reference, target, weights = [
            group[name + "_208"][:].tolist()
            for name in ("reference_voltage", "target_voltage", "measurement_weight")
        ]
    return {
        "reference_frame": {"real": reference},
        "target_frame": {"real": target},
        "metadata": {"measurement_weights": weights, **metadata},
    }


@pytest.mark.parametrize(
    ("plane", "residual"), [("lower", 0.71787622483), ("upper", 0.74200955755)]
)
def test_real_frame_549(plane, residual):
    engine = Reconstructor()
    sample = request(plane)
    result = engine.reconstruct(sample).arrays
    m = model(0.08)
    with np.load(CASE / "v1_reference.npz", allow_pickle=False) as ref:
        np.testing.assert_allclose(m.mesh.xy, ref["nodes"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(result["cell_connectivity"], ref["triangles"])
        np.testing.assert_allclose(
            result["conductivity_change"], ref[plane + "_delta"], atol=1e-9, rtol=1e-6
        )
    predicted = abs(m.solve(result["conductivity"])[0]) - abs(m.baseline[0])
    w = np.sqrt(sample["metadata"]["measurement_weights"])
    d = result["measured"]
    ratio = np.linalg.norm(w * (predicted - d)) / np.linalg.norm(w * d)
    assert abs(ratio - residual) < 1e-7
    sample["target_frame"] = sample["reference_frame"]
    np.testing.assert_array_equal(engine.reconstruct(sample).arrays["conductivity"], 1)


def test_cem_derivatives():
    m = model(0.08)
    v, jac, cj = m.baseline
    assert (len(v), jac.shape, cj.shape) == (208, (208, 3806), (208, 16))
    eps = 1e-3
    direction = np.linspace(-1, 1, len(m.mesh.cells))
    z = np.full(16, Z_CONTACT)
    dz = np.eye(16)[3] * Z_CONTACT
    numeric = (m.solve(1 + eps * direction)[0] - m.solve(1 - eps * direction)[0]) / (
        2 * eps
    )
    contact = (m.solve(contact=z + eps * dz)[0] - m.solve(contact=z - eps * dz)[0]) / (
        2 * eps
    )
    for analytic, fd in ((jac @ direction, numeric), (cj @ dz, contact)):
        assert np.linalg.norm(analytic - fd) < 1e-4 * np.linalg.norm(fd)


@pytest.mark.parametrize("route", ["noser_rm", "laplace_rm", "curvature_rm"])
def test_raw_orientation_zero_weight_and_prior(route):
    solver = Reconstructor()
    f = request(simulation_inverse_route=route, lambda_eff=0.035)
    f["metadata"]["measurement_weights"][13] = 0
    forward = solver.reconstruct(f).arrays
    f["metadata"]["difference_orientation"] = "reference_minus_target"
    f["target_frame"]["real"][13] += 1e3
    reverse = solver.reconstruct(f).arrays
    np.testing.assert_allclose(
        forward["conductivity_change"],
        -reverse["conductivity_change"],
        rtol=0,
        atol=1e-13,
    )
    assert abs(forward["measured"][13] + reverse["measured"][13] + 1e3) < 1e-9
    f["metadata"]["lambda_eff_custom_enabled"] = False
    assert solver.reconstruct(f).metadata["lambda_eff"] == 0.1


@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_phase_only_and_signed_voltage(precision):
    solver = Reconstructor()
    f = request(rm_dtype=precision, eit_value_mode="complex_admittance")
    f["reference_frame"]["imag"] = [0.0] * 208
    f["target_frame"] = {
        "real": f["reference_frame"]["real"],
        "imag": (np.arange(208) * 1e-6).tolist(),
    }
    data = solver.reconstruct(f).arrays
    assert data["conductivity"].dtype == np.dtype(precision)
    assert np.any(data["conductivity"].imag) and np.all(data["conductivity"].real == 1)
    np.testing.assert_allclose(
        data["simulated"],
        model(0.08).baseline[1] @ data["conductivity_change"],
        atol=1e-9,
    )


def test_reject_inconsistent_inputs_and_binding():
    engine = Reconstructor()
    f = request()
    f["measurement_weight"] = [1.0] * 208
    with pytest.raises(ValueError, match="Conflicting"):
        engine.reconstruct(f)
    with pytest.raises(ValueError, match="DataRoot"):
        engine.reconstruct(
            request(eithost_bound_mesh={"logical_mesh_fingerprint": "0" * 64})
        )
    with pytest.raises(ValueError, match="208"):
        engine.reconstruct(request(measurement_weights=[0.5]))
    with pytest.raises(ValueError, match="difference_mode"):
        engine.reconstruct(request(difference_mode="normalized"))
    assert disk(0.08).index != disk(0.12).index
