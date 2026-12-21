"""Recompute the measured planes and display, with no EitHost or Docker process."""

from argparse import ArgumentParser
from pathlib import Path

import h5py
import numpy as np

from pyeidors.api import Solver2D, reconstruct_pseudo3d

CASE = Path(__file__).resolve().parents[1] / "eithost/case"


def solve():
    solver = Solver2D(method="noser", alpha=0.01)
    planes = []
    with h5py.File(CASE / "paper_inputs.h5", "r") as data:
        for label in ("lower", "upper"):
            g = data[label]
            image = solver.reconstruct_sequence(
                g["reference"][:],
                g["target"][:],
                weights=g["weights"][:],
                blocks=g["block"][:],
                stream=label,
            )
            planes.append(image)
            print(label, image.metadata["dynamic_kalman_update_count"], "updates")
    volume = reconstruct_pseudo3d(*planes, layers=5)
    return planes, volume


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/api-measurements"))
    parser.add_argument(
        "--verify", action="store_true", help="Compare fields after computation"
    )
    args = parser.parse_args()
    planes, volume = solve()
    for name, field in zip(("lower", "upper"), planes):
        field.save(args.output / (name + ".svg"))
        field.save(args.output / (name + ".h5"))
    for extension in ("svg", "h5", "vtu"):
        volume.save(args.output / ("layers." + extension))
    if args.verify:
        with h5py.File(CASE / "paper_reference.h5", "r") as reference:
            for prefix, image in zip(("lower/", "upper/"), planes):
                for key in ("raw_conductivity", "conductivity"):
                    expected = reference[prefix + key][:]
                    actual = getattr(image, key)
                    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
                    print(prefix + key, "max error", np.abs(actual - expected).max())
            for key, actual in (
                ("values", volume.values),
                ("variance", volume.relative_variance),
                ("display_z", volume.z),
            ):
                expected = reference[key][:]
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
                print(key, "max error", np.abs(actual - expected).max())
        print("PASS: archived measurements, two 2D fields and their five-layer display")
    print("Output", args.output.resolve())


if __name__ == "__main__":
    main()
