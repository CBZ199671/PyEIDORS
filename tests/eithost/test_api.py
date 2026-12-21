"""Short public API contracts, without a host process or GPU."""

from xml.etree import ElementTree as ET
import json

import h5py
import numpy as np
import pytest

from pyeidors import Solver2D, Solver3D, reconstruct_2d, reconstruct_pseudo3d
from pyeidors.api import Pseudo3D, interpolate_pseudo3d
from pyeidors.api.__main__ import solve
from pyeidors.eithost import docker


def test_synthetic_api_and_export(tmp_path):
    s = Solver2D()
    v = s.forward()
    region = (
        np.linalg.norm(s.nodes[s.cells].mean(axis=1) - [0.12, 0.3], axis=1) < 0.25
    ) * 0.08
    h = 1e-3
    diff = (s.forward(1 + h * region) - s.forward(1 - h * region)) / (2 * h)
    np.testing.assert_allclose(diff, s.jacobian() @ region, atol=2e-8, rtol=1e-4)
    assert s.jacobian(contact=True).shape == (208, 16)
    assert s.channels[0].tolist() == [1, 0, 2, 3]
    frame = reconstruct_2d(v.reshape(16, 13), s.forward(1 + region))
    np.testing.assert_allclose(frame.conductivity - 1, frame.change, atol=1e-15)
    zero = solve(dict(kind="2d", reference=v.tolist(), target=v.tolist()))
    assert np.count_nonzero(zero.change) == 0
    display = Pseudo3D()
    p = display.reconstruct(frame, zero, display_z=[-1, 0, 0.6, 1], field="change")
    assert p.metadata["display_only"] and not p.metadata["true_3d_cem_inverse"]
    np.testing.assert_array_equal(
        p.values[[0, -1]], np.stack([frame.change, zero.change])
    )
    assert not p.relative_variance[[0, -1]].any()
    with h5py.File(p.save(tmp_path / "test.h5"), "r") as data:
        np.testing.assert_array_equal(data["display_layer_values"], p.values)
        assert json.loads(data.attrs["metadata_json"])["quantity"] == "change"
    root = ET.parse(p.save(tmp_path / "mesh.vtu"))
    assert int(root.find(".//Piece").attrib["NumberOfCells"]) == 3 * 3 * 2650
    assert ET.parse(frame.save(tmp_path / "plot.svg")).getroot().tag.endswith("svg")
    with pytest.raises(ValueError, match="same ordered"):
        reconstruct_pseudo3d(frame, reconstruct_2d(v, v, mesh="v1"))


def test_continuous_streams_and_atomic_batch():
    s = Solver2D()
    ref = s.forward()
    seq = np.stack([ref, ref * 1.01, ref * 1.015])
    a = s.reconstruct_sequence(ref, seq, blocks=[12, 13, 14], stream="a")
    assert a.metadata["dynamic_kalman_update_count"] == 3
    b = s.reconstruct(ref, seq[-1], stream="b", block=14)
    assert b.metadata["dynamic_kalman_update_count"] == 1
    with pytest.raises(ValueError, match="Reference changed"):
        s.reconstruct(seq[-1], ref, stream="a")
    weights = np.ones_like(seq)
    weights[-1, 1] = -1
    with pytest.raises(ValueError, match="Weights"):
        s.reconstruct_sequence(ref, seq, weights=weights, stream="a", reset=False)
    assert (
        s.reconstruct(ref, ref, stream="a", block=15).metadata[
            "dynamic_kalman_update_count"
        ]
        == 4
    )
    s.reset("a")
    assert (
        s.reconstruct(seq[-1], ref, stream="a", block=12).metadata[
            "dynamic_kalman_update_count"
        ]
        == 1
    )
    with pytest.raises(ValueError, match="increase"):
        s.reconstruct(ref, ref, stream="b", block=13)


def test_complex_and_raw_fields():
    s = Solver2D(mode="complex")
    v = s.forward()
    t = s.forward(1 + 0.02j)
    a = s.reconstruct(v, t)
    assert np.abs(a.change.imag).max() > 0
    with pytest.raises(ValueError, match="complex"):
        reconstruct_2d(v, t)
    with pytest.raises(ValueError, match="real"):
        reconstruct_pseudo3d(a, a)
    raw = interpolate_pseudo3d(
        a.nodes, a.cells, np.stack([a.change.imag, a.change.real]), layers=3
    )
    np.testing.assert_array_equal(raw.values[0], a.change.imag)


def test_conforming_prisms():
    s = Solver2D()
    img = reconstruct_2d(np.zeros(208), np.zeros(208))
    xyz, tet, *_ = reconstruct_pseudo3d(img, img, layers=2).as_tetrahedra()
    faces = np.vstack([np.delete(tet, index, axis=1) for index in range(4)])
    _, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    assert (
        counts.max() == 2
        and np.count_nonzero(counts == 1) == 2 * len(s.cells) + 2 * 144
    )
    assert (np.linalg.det(xyz[tet[:, 1:]] - xyz[tet[:, :1]]) > 0).all()


def test_volumetric_reciprocity_jacobian_and_linearized_fit():
    s = Solver3D.cylinder(electrodes_per_ring=5, current=0.2)
    v = s.forward()
    lookup = {tuple(c): value for c, value in zip(s.channels, v)}
    adjoint = np.array([lookup[(c, d, a, b)] for a, b, c, d in s.channels])
    np.testing.assert_allclose(v, adjoint, atol=1e-12)
    delta = 0.04 * (np.linalg.norm(s.centers - [0.5, 0.1, -0.4], axis=1) < 0.34)
    h = 1e-3
    fd = (s.forward(1 + h * delta) - s.forward(1 - h * delta)) / (2 * h)
    np.testing.assert_allclose(s.jacobian() @ delta, fd, atol=1e-10, rtol=2e-5)
    fit = s.reconstruct(v, s.forward(1 + delta))
    assert fit.dimension == 3 and not fit.metadata["display_only"]
    assert np.linalg.norm(fit.simulated - fit.measured) < 0.1 * np.linalg.norm(
        fit.measured
    )
    np.testing.assert_array_equal(s.reconstruct(v, v).change, 0)
    with pytest.raises(ValueError, match="signed voltages"):
        s.reconstruct(np.ones(208), np.ones(208))
    with pytest.raises(ValueError, match="only once"):
        Solver3D(
            s.nodes,
            s.cells,
            np.vstack([s.electrode_faces, s.electrode_faces[0]]),
            np.r_[s.electrode_ids, 0],
            s.channels,
            contact_impedance=0.01,
        )


def test_windows_offline_image_is_loaded_only_during_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(docker, "ROOT", tmp_path)
    monkeypatch.setattr(docker, "docker_cli", lambda: "docker.exe")
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "image.tar").touch()
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker/runtime.env").write_text(
        "SLIM_IMAGE=testcpu\nCLASSIC_IMAGE=classic\nOFFLINE_ARCHIVE=image.tar\n"
    )
    loads = []

    def invoke(args, **kwargs):
        if args[1] == "load":
            loads.append(args)
        else:
            assert args[1:3] == ["image", "inspect"]
        return docker.subprocess.CompletedProcess(args, 0 if loads else 1)

    monkeypatch.setattr(docker.subprocess, "run", invoke)
    with pytest.raises(RuntimeError, match="No local"):
        docker._windows_image()
    assert not loads
    assert docker._windows_image(prepare=True) == "testcpu"
    assert docker._windows_image() == "testcpu" and len(loads) == 1
