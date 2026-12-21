"""Protocol and state tests for one long-running EitHost worker."""

from io import BytesIO
import json

import h5py
import numpy as np
import pytest

from pyeidors.eithost import wire
from pyeidors.eithost.engine import Engine, SEQUENCE_SCHEMA


def frame(block, mode="fast_image", label="A", **options):
    md = {
        "block_number": block,
        "set_label": label,
        "dynamic_kalman_enabled": True,
        "dynamic_kalman_session_id": "s",
        "dynamic_kalman_fingerprint": "epoch-1",
        "dynamic_kalman_mode": mode,
    }
    md.update({"dynamic_kalman_" + k: v for k, v in options.items()})
    return {
        "metadata": md,
        "reference_frame": {"real": [0.0] * 208},
        "target_frame": {"real": (np.arange(208) * 1e-7 * block).tolist()},
    }


def read(group):
    return {
        k: group[k][()]
        for k in (
            "conductivity",
            "raw_conductivity",
            "dynamic_kalman_update_count",
            "dynamic_kalman_action_code",
            "dynamic_kalman_mode_code",
            "dynamic_kalman_total_latency_frames",
        )
    }


def single(engine, data):
    with h5py.File(BytesIO(engine.execute("reconstruct", wire.encode(data))), "r") as f:
        return read(f)


@pytest.mark.parametrize("mode", ["measurement", "fast_image"])
def test_batch_is_sequential_and_atomic(mode):
    e, reference = Engine(), Engine()
    requests = [frame(i, mode) for i in (1, 2, 3)]
    wrong = frame(4, mode)
    wrong["target_frame"]["real"].pop()
    with pytest.raises(ValueError):
        e.execute("reconstruct_sequence", wire.encode({"requests": [*requests, wrong]}))
    batch = e.execute("reconstruct_sequence", wire.encode({"requests": requests}))
    with h5py.File(BytesIO(batch), "r") as f:
        assert f.attrs["schema"] == SEQUENCE_SCHEMA
        for i, request in enumerate(requests):
            individual = single(reference, request)
            grouped = read(f[f"frames/{i:06d}"])
            for k, v in individual.items():
                np.testing.assert_array_equal(grouped[k], v)
            assert grouped["dynamic_kalman_update_count"] == i + 1
            assert grouped["dynamic_kalman_total_latency_frames"] == 2
            assert grouped["dynamic_kalman_mode_code"] == int(mode == "measurement")
    assert single(e, frame(4, mode))["dynamic_kalman_update_count"] == 4
    assert single(e, frame(5, mode, reset=True))["dynamic_kalman_action_code"] == 0
    assert (
        single(e, frame(6, mode, fingerprint="epoch-2"))["dynamic_kalman_update_count"]
        == 1
    )


def test_gate_uses_upstream_candidate_and_separates_sets():
    e = Engine()
    first = single(e, frame(1))
    assert single(e, frame(1, label="B"))["dynamic_kalman_update_count"] == 1
    spike = frame(2, innovation_gate="reject", innovation_candidate=True)
    spike["target_frame"]["real"] = [1.0] * 208
    output = single(e, spike)
    np.testing.assert_array_equal(first["conductivity"], output["conductivity"])
    assert output["dynamic_kalman_action_code"] == 2
    spike["metadata"].update(block_number=3, dynamic_kalman_innovation_candidate=False)
    assert single(e, spike)["dynamic_kalman_action_code"] == 1


def test_mixed_framing_and_errors(tmp_path):
    request = tmp_path / "输入 file.json"
    output = tmp_path / "output.h5"
    request.write_bytes(wire.encode(frame(1)))
    s, t = BytesIO(), BytesIO()
    wire.send(s, dict(id="hello", command="capabilities"))
    wire.send(
        s,
        dict(id="file", command="reconstruct", input=str(request), output=str(output)),
    )
    wire.send(s, dict(id="bad", command="reconstruct"), b"{}", fmt="json")
    wire.send(
        s, dict(id="memory", command="reconstruct"), wire.encode(frame(2)), fmt="json"
    )
    wire.send(s, dict(id="bye", command="shutdown"))
    s.seek(0)
    wire.serve(Engine(), s, t)
    t.seek(0)
    assert wire.TRANSPORT in wire.read_header(t)["metadata"]["transports"]
    assert wire.read_header(t)["status"] == "ok"
    with h5py.File(output, "r") as f:
        assert f["conductivity"].compression is None and not f["conductivity"].shuffle
        assert (
            json.loads(f.attrs["metadata_json"])["mesh_index_schema"]
            == "canonical-mesh-index-v2"
        )
    err = wire.read_header(t)
    assert (
        err["status"] == "error"
        and err["error_origin"] == "backend"
        and err["traceback"]
    )
    answer = wire.read_header(t)
    assert answer["id"] == "memory" and answer["payload_format"] == "hdf5"
    with h5py.File(BytesIO(wire.read_bytes(t, answer["payload_bytes"])), "r") as f:
        assert f["dynamic_kalman_update_count"][()] == 2
    assert wire.read_header(t)["id"] == "bye" and not t.read()


def test_protocol_limits():
    with pytest.raises(ValueError):
        wire.read_bytes(BytesIO(), wire.LIMIT + 1)
    with pytest.raises(EOFError):
        wire.read_bytes(BytesIO(b"abc"), 4)
    with pytest.raises(ValueError):
        Engine().execute("reconstruct_sequence", wire.encode({"requests": [{}] * 65}))
