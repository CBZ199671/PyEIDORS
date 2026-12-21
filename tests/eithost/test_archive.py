"""Minimal HDF5 archive fixtures for the optional user-selected pair reader."""

from pathlib import Path
import shutil
import json
from types import SimpleNamespace

import h5py
import pytest

HERE = Path(__file__).resolve().parents[2] / "examples/eithost"


def test_explicit_archive_pair(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    from archive_input import read_block, select_case, validate_pair, ticks, shard

    args = SimpleNamespace(
        single=None, lower="lower.h5", upper="upper.h5", block=549, archive=tmp_path
    )
    case = select_case(args, {})
    for i, plane in enumerate(("lower", "upper")):
        p = tmp_path / args.__dict__[plane]
        shutil.copyfile(HERE / "case" / p.name, p)
        read_block(case, plane, tmp_path, HERE)
    with pytest.raises(ValueError, match="stamps"):
        validate_pair(case, False)
    for i, plane in enumerate(("lower", "upper")):
        p = tmp_path / case["planes"][plane]["archive_file"]
        stamp = case["planes"][plane]["acquired_at_utc"]
        # Synthetic acquisition stamps exercise the schema only. The bundled
        # excerpts are kept unmodified and are never claimed to carry them.
        synthetic = {
            "SessionId": "00000000-0000-0000-0000-000000000001",
            "Round": 549,
            "Slot": i,
            "Qualified": True,
            "Profile": "plant-dual-tdm-10000-20-8-4-3frames-v2",
            "FrequencyTuningWord": 5592,
            "SampleMidpoint": stamp,
            "CaptureStartedAt": "2026-09-20T09:38:07.0000000+00:00",
            "TimingUncertaintyMilliseconds": 2.0,
        }
        with h5py.File(p, "a") as f:
            f[case["group"] + "/demod/time_division_json"] = json.dumps(synthetic)
        read_block(case, plane, tmp_path, HERE)
    validate_pair(case, False)
    lower, upper = case["planes"].values()
    assert ticks(upper["acquired_at_utc"]) - ticks(lower["acquired_at_utc"]) == 1640082
    upper["time_division"]["SessionId"] = "00000000-0000-0000-0000-000000000002"
    with pytest.raises(ValueError, match="sessions"):
        validate_pair(case, False)
    with pytest.raises(ValueError, match="relative"):
        shard(tmp_path, "../outside.h5")
