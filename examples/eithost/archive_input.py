"""Read only a requested run/block, with explicit admission of paired frames."""

from datetime import datetime, timezone
import json
import re
from uuid import UUID

import h5py
import numpy as np

PROFILES = {
    "plant-dual-tdm-10000-20-8-4-3frames-v2": 10_000 * 16_777_216 // 30_000_000,
    "plant-dual-tdm-3125-20-8-4-v1": 1747,
}


def ticks(stamp):
    """Keep all seven 100 ns digits emitted by .NET, also on Python 3.10."""
    match = re.fullmatch(r"(.{19})(?:\.(\d{1,7}))?(Z|[+-]\d\d:\d\d)", stamp)
    if not match:
        raise ValueError(f"Unexpected acquisition timestamp: {stamp}")
    clock, fraction, zone = match.groups()
    date = datetime.fromisoformat(clock + zone.replace("Z", "+00:00"))
    elapsed = date - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (elapsed.days * 86400 + elapsed.seconds) * 10_000_000 + int(
        (fraction or "").ljust(7, "0")
    )


def shard(root, relative):
    p = (root / relative.replace("\\", "/")).resolve()
    if not p.is_relative_to(root.resolve()) or p.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("Provide a relative HDF5 shard path inside the archive")
    return p


def select_case(args, bundled):
    """The built-in paper case is fixed by two run IDs and both epochs."""
    if not any((args.single, args.lower, args.upper, args.block is not None)):
        return bundled
    if not args.archive or not args.block or args.block < 1:
        raise ValueError("Selecting a frame requires --archive and a positive --block")
    if args.single and (args.lower or args.upper):
        raise ValueError("Select a single frame or a pair")
    if bool(args.lower) != bool(args.upper):
        raise ValueError("Explicit pairs require both --lower and --upper")
    if args.single:
        paths = {"single": args.single}
    elif args.lower:
        paths = {"lower": args.lower, "upper": args.upper}
    else:
        paths = {name: info["archive_file"] for name, info in bundled["planes"].items()}
    return {
        "label": "EitHost archive selection",
        "block": args.block,
        "group": f"/blocks/{args.block:08d}",
        "planes": {p: {"archive_file": path} for p, path in paths.items()},
    }


def read_block(case, plane, archive, here):
    info = case["planes"][plane]
    path = (
        shard(archive, info["archive_file"])
        if archive
        else here / "case" / f"{plane}.h5"
    )
    with h5py.File(path, "r") as file:
        block = file[case["group"]]
        run = block["metadata/run"]
        uid = run["experiment_run_id"].asstr()[()]
        if UUID(uid).int == 0 or int(run["block_number"][()]) != case["block"]:
            raise ValueError(f"Invalid {plane} run or block")
        stage = block.get("metadata/stages/reconstruction")
        if stage is not None and (
            "complete" not in stage or int(stage["complete"][()]) != 1
        ):
            raise ValueError("Incomplete archived reconstruction")
        source = stage if stage is not None and "reference_epoch" in stage else run
        epoch = int(source["reference_epoch"][()])
        stamp = run["acquired_at_utc"].asstr()[()]
        if "run_id" in info and (
            uid != info["run_id"] or epoch != info["reference_epoch"]
        ):
            raise ValueError(f"Unexpected {plane} run or reference epoch")
        info.update(run_id=uid, reference_epoch=epoch, acquired_at_utc=stamp)
        info.setdefault("device", uid[:8])
        if "demod/time_division_json" in block:
            info["time_division"] = json.loads(
                block["demod/time_division_json"].asstr()[()]
            )
        vectors = tuple(
            block["input/" + name + "_208"][:].astype(float)
            for name in ("reference_voltage", "target_voltage", "measurement_weight")
        )
    if np.any(vectors[0] < 0) or np.any(vectors[1] < 0):
        raise ValueError("This offline example expects voltage magnitudes")
    return vectors, stamp


def validate_pair(case, published):
    """Never infer pairing from just a time match or an equal block number."""
    lower, upper = (case["planes"][name] for name in ("lower", "upper"))
    if UUID(lower["run_id"]) == UUID(upper["run_id"]):
        raise ValueError("Two different source runs are required")
    stamps = [plane.get("time_division") for plane in (lower, upper)]
    skew = (ticks(upper["acquired_at_utc"]) - ticks(lower["acquired_at_utc"])) / 10_000
    if not 0 < skew <= 1500:
        raise ValueError("Invalid order or time separation")
    if published and stamps == [None, None]:
        # The two minimal excerpts carry a pinned pair identity in case.json.
        return
    if not all(isinstance(s, dict) for s in stamps):
        raise ValueError("Arbitrary pairs need both demod/time_division_json stamps")
    for i, (s, plane) in enumerate(zip(stamps, (lower, upper))):
        if (
            s["Slot"] != i
            or s["Round"] != case["block"]
            or s["Qualified"] is not True
            or UUID(s["SessionId"]).int == 0
            or s["Profile"] not in PROFILES
            or s["FrequencyTuningWord"] != PROFILES[s["Profile"]]
            or ticks(s["SampleMidpoint"]) != ticks(plane["acquired_at_utc"])
            or ticks(s["CaptureStartedAt"]) >= ticks(s["SampleMidpoint"])
            or not 0 <= s["TimingUncertaintyMilliseconds"] <= 50
        ):
            raise ValueError("Unqualified or inconsistent time-division frame")
    if any(
        stamps[0][key] != stamps[1][key]
        for key in ("SessionId", "Round", "Profile", "FrequencyTuningWord")
    ):
        raise ValueError("Pair crosses sessions, rounds or acquisition profiles")
    if skew + sum(s["TimingUncertaintyMilliseconds"] for s in stamps) > 1500:
        raise ValueError("Pair uncertainty exceeds the EitHost skew budget")
