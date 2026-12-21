"""Paper inputs, extracted from just the two documented EitHost shards.

The optional verification fields are loaded by a separate function, only after
reconstruction. No stored state, Jacobian, reconstruction matrix or weights of
the interpolation operator are needed to run this example.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from archive_input import shard, ticks

HERE = Path(__file__).resolve().parent
CASE = HERE / "case"
PLANES = ("lower", "upper")
FIRST = {"lower": 116, "upper": 145}
FINAL = 549
PAIR = "e3e462692edd94eee31ab705e161d9fdfe4b8a8532962baca4f2ee5dae481609"
VOLUME = "runs/20260920/9cc4e44ef7f54b32a159b59ae502931e/pseudo3d/pseudo3d_000000.h5"
INPUTS = "paper_inputs.h5"
EXPECTED = "paper_reference.h5"


def paper_case(block=FINAL):
    raw = json.loads((CASE / "case.json").read_text(encoding="utf-8"))
    return {
        "label": f"EitHost measurement, cycle {block}",
        "archive_doi": raw["archive_doi"],
        "block": block,
        "group": f"/blocks/{block:08d}",
        "planes": raw["planes"],
    }


def read_history(case, plane, archive=None):
    """Read a single reference epoch. Never bridge a missing or reordered block."""
    start, stop = FIRST[plane], case["block"]
    if not start <= stop <= FINAL:
        raise ValueError(f"{plane} input window is {start}–{FINAL}")
    descriptor = case["planes"][plane]
    length = stop - start + 1
    values = {}
    if archive is None:
        with (CASE / INPUTS).open("rb") as stream, h5py.File(stream, "r") as f:
            group = f[plane]
            if (
                group.attrs["run_id"] != descriptor["run_id"]
                or group.attrs["reference_epoch"] != descriptor["reference_epoch"]
            ):
                raise ValueError("Unexpected bundled run or epoch")
            for name in ("block", "target", "weights", "time_division", "acquired_at"):
                values[name] = group[name][:length]
            values["reference"] = group["reference"][:]
    else:
        with h5py.File(shard(archive, descriptor["archive_file"]), "r") as f:
            fields = {
                k: []
                for k in ("block", "target", "weights", "acquired_at", "time_division")
            }
            for block in range(start, stop + 1):
                g = f[f"blocks/{block:08d}"]
                run = g["metadata/run"]
                stage = g["metadata/stages/reconstruction"]
                if (
                    run["experiment_run_id"].asstr()[()] != descriptor["run_id"]
                    or int(run["block_number"][()]) != block
                    or int(stage["complete"][()]) != 1
                    or int(stage["reference_epoch"][()])
                    != descriptor["reference_epoch"]
                ):
                    raise ValueError(f"Missing or incompatible {plane} block {block}")
                inputs = g["input"]
                ref = inputs["reference_voltage_208"][:]
                if block == start:
                    values["reference"] = ref
                elif not np.array_equal(ref, values["reference"]):
                    raise ValueError(f"{plane} reference changed at {block}")
                fields["target"].append(inputs["target_voltage_208"][:])
                fields["weights"].append(inputs["measurement_weight_208"][:])
                fields["block"].append(block)
                fields["acquired_at"].append(
                    run["acquired_at_utc"].asstr()[()].encode()
                )
                fields["time_division"].append(
                    g["demod/time_division_json"].asstr()[()].encode()
                )
            values.update({k: np.asarray(v) for k, v in fields.items()})
    if (
        values["target"].shape != (length, 208)
        or values["weights"].shape != (length, 208)
        or values["reference"].shape != (208,)
        or np.any(values["reference"] < 0)
        or np.any(values["target"] < 0)
        or not np.array_equal(values["block"], np.arange(start, stop + 1))
    ):
        raise ValueError("Incompatible channel layout or discontinuous history")
    stamps = [ticks(s.decode()) for s in values["acquired_at"]]
    if len(stamps) != length or np.any(np.diff(stamps) <= 0):
        raise ValueError("Unexpected order of EitHost acquisition times")
    descriptor.update(
        acquired_at_utc=values["acquired_at"][-1].decode(),
        time_division=json.loads(values["time_division"][-1].decode()),
        first_block=start,
    )
    return values


def verification_fields(archive, planes, pair):
    """Read only verification data, never a source for either inverse problem."""
    names = (
        "raw_conductivity",
        "conductivity",
        "image_quality_score",
        "weighted_system_condition_number",
    )
    if archive is None:
        with (CASE / EXPECTED).open("rb") as stream, h5py.File(stream, "r") as f:
            keys = [plane + "/" + name for plane in planes for name in names]
            if pair:
                keys += ["display_z", "values", "variance"]
            return {name: f[name][()] for name in keys}
    case = paper_case()
    result = {}
    for plane in planes:
        info = case["planes"][plane]
        with h5py.File(shard(archive, info["archive_file"]), "r") as f:
            group = f[case["group"] + "/reconstruction"]
            for name in names:
                result[plane + "/" + name] = group[name][()]
    if pair:
        with h5py.File(shard(archive, VOLUME), "r") as f:
            g = f["pairs/" + PAIR]
            if g["metadata/stages/pseudo3d/complete"][()] != 1:
                raise ValueError("Incomplete paired archive")
            group = g["pseudo3d"]
            meta = json.loads(group["metadata_json"].asstr()[()])
            for name in PLANES:
                src = meta[name.capitalize()]
                if (
                    src["BlockNumber"] != FINAL
                    or src["RunId"] != case["planes"][name]["run_id"]
                ):
                    raise ValueError("Wrong verification pair")
            result["values"] = group["layer_triangle_values"][:]
            result["variance"] = group["relative_variance"][:]
            result["display_z"] = group["display_z"][:]
    return result


def extract(archive, output):
    """Regenerate the distributable measurements and independent test fixtures."""
    output.mkdir(parents=True, exist_ok=True)
    case = paper_case()
    with (output / INPUTS).open("xb") as stream, h5py.File(stream, "w") as f:
        for name in PLANES:
            values = read_history(case, name, archive)
            group = f.create_group(name)
            group.attrs["run_id"] = case["planes"][name]["run_id"]
            group.attrs["reference_epoch"] = case["planes"][name]["reference_epoch"]
            for key, array in values.items():
                group.create_dataset(
                    key,
                    data=array,
                    compression="gzip" if array.dtype.kind == "S" else None,
                )
            group["unix_ticks"] = np.asarray(
                [ticks(s.decode()) for s in values["acquired_at"]], dtype="<i8"
            )
    with (output / EXPECTED).open("xb") as stream, h5py.File(stream, "w") as f:
        for key, array in verification_fields(archive, PLANES, True).items():
            f[key] = array
    with h5py.File(shard(archive, VOLUME), "r") as f:
        np.savez_compressed(
            output / "eithost_2650.npz",
            nodes=f["mesh/node_coords"][:],
            cells=f["mesh/triangle_connectivity"][:].astype("<i4"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    extract(args.archive, args.output)
